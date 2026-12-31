//! Untyped copies: `to_hbm` on host bytes, `to_host` on device bytes, as tensors move, and `copy`
//! between device bytes.

use std::future::Future;

use super::{
    HbmBuffer, HbmBufferSlice, HbmBufferSliceMut, HostBuffer, HostBufferSlice, HostBufferSliceMut, IntoOutput, Kind,
    Prepared, Region, Submitted, Work,
};
use crate::Error;
use crate::backend::Backend;
use crate::context::{Dma, DmaContext};

impl<B: Backend> DmaContext<{ Dma::Pcie }, B> {
    /// Copies host bytes into existing HBM slices in one runtime write, in pair order.
    /// A length mismatch in any pair refuses the whole batch before copying.
    pub fn to_hbm<'a>(
        &'a mut self,
        pairs: impl IntoIterator<Item = (impl Into<HostBufferSlice<'a>>, impl Into<HbmBufferSliceMut<'a, B>>)>,
    ) -> Prepared<Write<'a, B>> {
        Prepared::new(Write {
            device: self.device(),
            pairs: pairs.into_iter().map(|(host, to)| (host.into(), to.into())).collect(),
        })
    }

    /// Copies existing HBM slices into host bytes in one runtime read, in pair order.
    /// A length mismatch in any pair refuses the whole batch before copying.
    pub fn to_host<'a>(
        &'a mut self,
        pairs: impl IntoIterator<Item = (impl Into<HbmBufferSlice<'a, B>>, impl Into<HostBufferSliceMut<'a>>)>,
    ) -> Prepared<Read<'a, B>> {
        Prepared::new(Read {
            device: self.device(),
            pairs: pairs
                .into_iter()
                .map(|(from, host)| (from.into(), host.into()))
                .collect(),
        })
    }

    /// Copies existing HBM slices into existing HBM slices of the same chips in one runtime copy.
    /// A length or chip mismatch in any pair refuses the whole batch before copying.
    pub fn copy<'a>(
        &'a mut self,
        pairs: impl IntoIterator<Item = (impl Into<HbmBufferSlice<'a, B>>, impl Into<HbmBufferSliceMut<'a, B>>)>,
    ) -> Prepared<Copy<'a, B>> {
        Prepared::new(Copy {
            device: self.device(),
            pairs: pairs.into_iter().map(|(from, to)| (from.into(), to.into())).collect(),
        })
    }
}

/// A batch of host-to-HBM copies, as a [`Prepared`] holds it; see [`DmaContext::to_hbm`].
#[doc(hidden)]
#[derive(Debug)]
pub struct Write<'a, B: Backend> {
    device: &'a B::Device,
    pairs: Vec<(HostBufferSlice<'a>, HbmBufferSliceMut<'a, B>)>,
}

impl<B: Backend> Work for Write<'_, B> {
    type Output = ();
    type Future = impl Future<Output = Result<(), Error>> + Send + 'static;

    fn submit(self) -> Submitted<Self::Future> {
        let matched = (self.pairs.iter()).all(|(host, to)| host.0.len() == to.region.host_len());
        let written = matched.then(|| B::write(self.device, self.pairs));
        Submitted(async move {
            written
                .ok_or(Error::Invalid("the host bytes do not match the memory on its chips"))?
                .await
        })
    }
}

/// A batch of HBM-to-host copies, as a [`Prepared`] holds it; see [`DmaContext::to_host`].
#[doc(hidden)]
#[derive(Debug)]
pub struct Read<'a, B: Backend> {
    device: &'a B::Device,
    pairs: Vec<(HbmBufferSlice<'a, B>, HostBufferSliceMut<'a>)>,
}

impl<B: Backend> Work for Read<'_, B> {
    type Output = ();
    type Future = impl Future<Output = Result<(), Error>> + Send + 'static;

    fn submit(self) -> Submitted<Self::Future> {
        let matched = (self.pairs.iter()).all(|(from, host)| host.0.len() == from.region.host_len());
        let read = matched.then(|| B::read(self.device, self.pairs));
        Submitted(async move {
            read.ok_or(Error::Invalid("the host bytes do not match the memory on its chips"))?
                .await
        })
    }
}

/// A batch of copies within HBM, as a [`Prepared`] holds it; see [`DmaContext::copy`].
#[doc(hidden)]
#[derive(Debug)]
pub struct Copy<'a, B: Backend> {
    device: &'a B::Device,
    pairs: Vec<(HbmBufferSlice<'a, B>, HbmBufferSliceMut<'a, B>)>,
}

impl<B: Backend> Work for Copy<'_, B> {
    type Output = ();
    type Future = impl Future<Output = Result<(), Error>> + Send + 'static;

    fn submit(self) -> Submitted<Self::Future> {
        let copied = if (self.pairs.iter()).any(|(from, to)| from.region.bytes.len() != to.region.bytes.len()) {
            Err(Error::Invalid(
                "the source and destination slices have different lengths",
            ))
        } else if self.pairs.iter().any(|(from, to)| from.region.chips != to.region.chips) {
            Err(Error::Invalid(
                "the source and destination slices select different chips",
            ))
        } else {
            Ok(B::copy(self.device, self.pairs))
        };
        Submitted(async move { copied?.await })
    }
}

impl HostBuffer {
    /// Prepares a copy of these bytes to HBM; see [`HostBufferSlice::to_hbm`].
    pub fn to_hbm<'t, B: Backend>(&'t self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<ToHbm<'t, B>> {
        HostBufferSlice::from(self).to_hbm(dma)
    }
}

impl<'t> HostBufferSlice<'t> {
    /// Prepares a copy of these bytes to HBM, once the device work submitted before it on the
    /// destination ended: `.await` copies them into a fresh buffer that holds an
    /// equal share on every chip, `.output(to)` into existing memory whose chips hold exactly these
    /// bytes, chip after chip in rank order.
    pub fn to_hbm<B: Backend>(self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<ToHbm<'t, B>> {
        Prepared::new(ToHbm { from: self, dma })
    }
}

impl<B: Backend> HbmBuffer<B> {
    /// Prepares a copy of this buffer to the host; see [`HbmBufferSlice::to_host`].
    pub fn to_host<'t>(&'t self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<ToHost<'t, B>> {
        HbmBufferSlice::from(self).to_host(dma)
    }

    /// Prepares a copy of this buffer within the device; see [`HbmBufferSlice::copy`].
    pub fn copy<'t>(&'t self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<CopyToHbm<'t, B>> {
        HbmBufferSlice::from(self).copy(dma)
    }
}

impl<'t, B: Backend> HbmBufferSlice<'t, B> {
    /// Prepares a copy of this memory to the host, chip after chip in rank order, once the device
    /// work submitted before it that writes the memory ended: `.await` copies it into a fresh
    /// [`HostBuffer`], `.output(to)` into host bytes of exactly its length.
    pub fn to_host(self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<ToHost<'t, B>> {
        Prepared::new(ToHost { from: self, dma })
    }

    /// Prepares a copy of this memory within its chips, once the conflicting device work submitted
    /// before it ended: `.await` copies every chip's part into a fresh [`HbmBuffer`], `.output(to)`
    /// into existing memory of the same length on the same chips.
    pub fn copy(self, dma: &'t mut DmaContext<{ Dma::Pcie }, B>) -> Prepared<CopyToHbm<'t, B>> {
        Prepared::new(CopyToHbm { from: self, dma })
    }
}

/// A host-to-HBM copy of bytes, as a [`Prepared`] holds it; see [`HostBufferSlice::to_hbm`].
#[doc(hidden)]
#[derive(Debug)]
pub struct ToHbm<'t, B: Backend> {
    from: HostBufferSlice<'t>,
    dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
}

impl<B: Backend> Work for ToHbm<'_, B> {
    type Output = HbmBuffer<B>;
    type Future = impl Future<Output = Result<HbmBuffer<B>, Error>> + Send + 'static;

    fn submit(self) -> Submitted<Self::Future> {
        let device = self.dma.device();
        let chips = usize::from(B::topology(device).chips);
        let len = self.from.0.len();
        let written = if len.is_multiple_of(chips) {
            B::alloc(device, Kind::Dram, len / chips).map(|buffer| {
                let mut buffer = HbmBuffer::new(buffer);
                (B::write(device, vec![(self.from, (&mut buffer).into())]), buffer)
            })
        } else {
            Err(Error::Invalid("the host bytes do not split evenly across the chips"))
        };
        Submitted(async move {
            let (written, buffer) = written?;
            written.await?;
            Ok(buffer)
        })
    }
}

/// Copies into a buffer or a [`HbmBuffer::slice_mut`] of one.
impl<'t, B: Backend, T: Into<HbmBufferSliceMut<'t, B>>> IntoOutput<T> for ToHbm<'t, B> {
    type Write = Write<'t, B>;

    fn output(self, to: T) -> Self::Write {
        Write {
            device: self.dma.device(),
            pairs: vec![(self.from, to.into())],
        }
    }
}

/// An HBM-to-host copy of bytes, as a [`Prepared`] holds it; see [`HbmBufferSlice::to_host`].
#[doc(hidden)]
#[derive(Debug)]
pub struct ToHost<'t, B: Backend> {
    from: HbmBufferSlice<'t, B>,
    dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
}

impl<B: Backend> Work for ToHost<'_, B> {
    type Output = HostBuffer;
    type Future = impl Future<Output = Result<HostBuffer, Error>> + Send + 'static;

    fn submit(self) -> Submitted<Self::Future> {
        let submitted = B::alloc_host(self.from.region.host_len()).map(|mut host| {
            let read = B::read(self.dma.device(), vec![(self.from, (&mut host).into())]);
            (host, read)
        });
        Submitted(async move {
            let (host, read) = submitted?;
            read.await?;
            Ok(host)
        })
    }
}

/// Copies into host bytes or a [`HostBuffer`].
impl<'t, B: Backend, T: Into<HostBufferSliceMut<'t>>> IntoOutput<T> for ToHost<'t, B> {
    type Write = Read<'t, B>;

    fn output(self, to: T) -> Self::Write {
        Read {
            device: self.dma.device(),
            pairs: vec![(self.from, to.into())],
        }
    }
}

/// A copy of bytes within HBM, as a [`Prepared`] holds it; see [`HbmBufferSlice::copy`].
#[doc(hidden)]
#[derive(Debug)]
pub struct CopyToHbm<'t, B: Backend> {
    from: HbmBufferSlice<'t, B>,
    dma: &'t mut DmaContext<{ Dma::Pcie }, B>,
}

impl<B: Backend> Work for CopyToHbm<'_, B> {
    type Output = HbmBuffer<B>;
    type Future = impl Future<Output = Result<HbmBuffer<B>, Error>> + Send + 'static;

    fn submit(self) -> Submitted<Self::Future> {
        let device = self.dma.device();
        let copied = if self.from.region.chips != Region::whole(self.from.buffer).chips {
            Err(Error::Invalid("a fresh buffer spans every chip of the device"))
        } else {
            B::alloc(device, Kind::Dram, self.from.region.bytes.len()).map(|buffer| {
                let mut buffer = HbmBuffer::new(buffer);
                (B::copy(device, vec![(self.from, (&mut buffer).into())]), buffer)
            })
        };
        Submitted(async move {
            let (copied, buffer) = copied?;
            copied.await?;
            Ok(buffer)
        })
    }
}

/// Copies into a buffer or a [`HbmBuffer::slice_mut`] of one.
impl<'t, B: Backend, T: Into<HbmBufferSliceMut<'t, B>>> IntoOutput<T> for CopyToHbm<'t, B> {
    type Write = Copy<'t, B>;

    fn output(self, to: T) -> Self::Write {
        Copy {
            device: self.dma.device(),
            pairs: vec![(self.from, to.into())],
        }
    }
}
