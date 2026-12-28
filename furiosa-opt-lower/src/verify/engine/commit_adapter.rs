//! Commit trim, commit cast and valid count packing: the widths one Commit Adapter write may use.

use furiosa_mapping::{Mapping, MappingExt};
use furiosa_opt_lower_types::{COMMIT_BASE_SIZE, COMMIT_VALID_PACKET_SIZES};

use crate::verify::{ElementSizeError, size_in_bytes};

/// Why a commit trim is not realizable on the Commit Adapter.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CommitTrimError {
    /// The element width cannot describe a whole byte sequence.
    #[error(transparent)]
    ElementSize(#[from] ElementSizeError),
    /// The output packet is not one of the hardware commit widths.
    #[error("commit_trim output packet must be one of {COMMIT_VALID_PACKET_SIZES:?} bytes, got {0}")]
    InvalidWidth(usize),
    /// The output packet is not a resize (trimming) of the input.
    #[error("commit_trim packet mismatch. Expected {in_packet} or a trimming of it, got {out_packet}")]
    PacketMismatch { in_packet: Mapping, out_packet: Mapping },
}

/// Inputs used to configure a commit trim.
pub struct CommitTrimInput {
    pub in_packet: Mapping,
    pub out_packet: Mapping,
    pub element_bits: usize,
}

/// The conversion performed by the Commit Adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitCastKind {
    F32ToBf16,
}

/// The post-trim packet is not a width a converting commit can write.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CommitCastError {
    /// The element width cannot describe a whole byte sequence.
    #[error(transparent)]
    ElementSize(#[from] ElementSizeError),
    /// The post-trim packet is not a supported width for the conversion.
    #[error("commit_cast input packet is {commit_in_size} B, not one of {legal:?} B for {unit} B conversion units")]
    InvalidWidth {
        /// Post-trim packet width, in pre-cast bytes.
        commit_in_size: usize,
        /// Bytes covered by one conversion unit.
        unit: usize,
        /// Hardware commit widths this conversion admits.
        legal: Vec<usize>,
    },
}

/// Inputs used to configure a commit cast.
pub struct CommitCastInput {
    pub in_packet: Mapping,
    pub kind: CommitCastKind,
}

impl CommitCastKind {
    fn in_bits(self) -> usize {
        match self {
            Self::F32ToBf16 => 32,
        }
    }

    fn out_bits(self) -> usize {
        match self {
            Self::F32ToBf16 => 16,
        }
    }
}

/// The output packet must be a supported hardware width and a resize of the input.
pub fn config_commit_trim(input: CommitTrimInput) -> Result<(), CommitTrimError> {
    let out_packet_bytes = size_in_bytes(input.element_bits, input.out_packet.size())?;
    if !COMMIT_VALID_PACKET_SIZES.contains(&out_packet_bytes) {
        return Err(CommitTrimError::InvalidWidth(out_packet_bytes));
    }
    if !input.out_packet.is_resize_of(&input.in_packet) {
        return Err(CommitTrimError::PacketMismatch {
            in_packet: input.in_packet,
            out_packet: input.out_packet,
        });
    }
    Ok(())
}

/// Checks that a commit cast's input packet has a supported hardware width.
pub fn config_commit_cast(input: CommitCastInput) -> Result<(), CommitCastError> {
    let unit = COMMIT_BASE_SIZE * (input.kind.in_bits() / input.kind.out_bits());
    let commit_in_size = size_in_bytes(input.kind.in_bits(), input.in_packet.size())?;
    let legal: Vec<_> = COMMIT_VALID_PACKET_SIZES
        .into_iter()
        .filter(|size| size.is_multiple_of(unit))
        .collect();
    if legal.contains(&commit_in_size) {
        return Ok(());
    }
    Err(CommitCastError::InvalidWidth {
        commit_in_size,
        unit,
        legal,
    })
}

/// Why a valid count packing is not realizable on the Commit Adapter, or its packed stream cannot
/// land in the destination.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CommitValidCountPackError {
    /// The element width cannot describe a whole byte sequence.
    #[error(transparent)]
    ElementSize(#[from] ElementSizeError),
    /// The kept packet is not a leading part of the trimmed packet.
    #[error(
        "commit_valid_count_pack keeps a packet's leading elements: {out_packet} is not a leading part of {in_packet}"
    )]
    NotLeading { in_packet: Mapping, out_packet: Mapping },
    /// The trimmed packet is not the kept bytes rounded up to one commit write.
    #[error(
        "commit_valid_count_pack packs a packet of its kept bytes rounded up to {COMMIT_BASE_SIZE}: \
         {kept_bytes} kept bytes in a {packet_bytes}-byte packet"
    )]
    NotRounded { packet_bytes: usize, kept_bytes: usize },
    /// The destination does not hold the packed stream back to back in stream order.
    #[error(
        "a packed stream [Time {in_time}] x [Packet {kept}] lands back to back in stream order, so the DM \
         element must be that stream, got {element}"
    )]
    NotStream {
        in_time: Mapping,
        kept: Mapping,
        element: Mapping,
    },
    /// The packed bytes end inside a commit write, which would write past the destination.
    #[error("a packed stream of {bytes} bytes ends inside a {COMMIT_BASE_SIZE}-byte commit write")]
    PartialWrite { bytes: usize },
}

/// Inputs used to configure a valid count packing.
pub struct CommitValidCountPackInput {
    pub in_packet: Mapping,
    pub out_packet: Mapping,
    pub element_bits: usize,
}

/// Inputs used to place a packed stream in DM.
pub struct CommitPackedInput {
    pub in_time: Mapping,
    pub kept: Mapping,
    pub element: Mapping,
    pub element_bits: usize,
}

/// The kept packet must be a leading part of the trimmed packet, whose bytes are the kept bytes rounded
/// up to one commit write: the engine cuts its stream into such packets and keeps each one's head.
pub fn config_commit_valid_count_pack(input: CommitValidCountPackInput) -> Result<(), CommitValidCountPackError> {
    let packet_bytes = size_in_bytes(input.element_bits, input.in_packet.size())?;
    let kept_bytes = size_in_bytes(input.element_bits, input.out_packet.size())?;
    if !input.out_packet.is_resize_of(&input.in_packet) {
        return Err(CommitValidCountPackError::NotLeading {
            in_packet: input.in_packet,
            out_packet: input.out_packet,
        });
    }
    if packet_bytes != kept_bytes.next_multiple_of(COMMIT_BASE_SIZE) {
        return Err(CommitValidCountPackError::NotRounded {
            packet_bytes,
            kept_bytes,
        });
    }
    Ok(())
}

/// Returns the packed run's length in elements: the engine writes the kept elements back to back, in
/// stream order and in whole commit writes, so the destination must be exactly that run.
pub fn config_commit_packed(input: CommitPackedInput) -> Result<usize, CommitValidCountPackError> {
    let stream = input.in_time.clone().pair(input.kept.clone()).normalize();
    if input.element.normalize() != stream {
        return Err(CommitValidCountPackError::NotStream {
            in_time: input.in_time,
            kept: input.kept,
            element: input.element,
        });
    }
    let bytes = size_in_bytes(input.element_bits, stream.size())?;
    if !bytes.is_multiple_of(COMMIT_BASE_SIZE) {
        return Err(CommitValidCountPackError::PartialWrite { bytes });
    }
    Ok(stream.size())
}

#[cfg(test)]
mod tests {
    use furiosa_mapping::*;

    use super::*;

    axes![One = 1, Six = 6, Eight = 8];

    #[test]
    fn commit_trim_rejects_a_partial_byte() {
        assert_eq!(
            config_commit_trim(CommitTrimInput {
                in_packet: <m![One]>::to_value(),
                out_packet: <m![One]>::to_value(),
                element_bits: 4,
            }),
            Err(CommitTrimError::ElementSize(ElementSizeError::NotByteAligned {
                elements: 1,
                element_bits: 4,
            }))
        );
    }

    #[test]
    fn f32_to_bf16_accepts_a_supported_input_width() {
        assert_eq!(
            config_commit_cast(CommitCastInput {
                in_packet: <m![Eight]>::to_value(),
                kind: CommitCastKind::F32ToBf16,
            }),
            Ok(())
        );
    }

    #[test]
    fn f32_to_bf16_rejects_an_unsupported_input_width() {
        assert_eq!(
            config_commit_cast(CommitCastInput {
                in_packet: <m![Six]>::to_value(),
                kind: CommitCastKind::F32ToBf16,
            }),
            Err(CommitCastError::InvalidWidth {
                commit_in_size: 24,
                unit: 16,
                legal: vec![16, 32],
            })
        );
    }

    #[test]
    fn f32_to_bf16_rejects_an_aligned_width_beyond_the_commit_limit() {
        axes![Twelve = 12];

        assert_eq!(
            config_commit_cast(CommitCastInput {
                in_packet: <m![Twelve]>::to_value(),
                kind: CommitCastKind::F32ToBf16,
            }),
            Err(CommitCastError::InvalidWidth {
                commit_in_size: 48,
                unit: 16,
                legal: vec![16, 32],
            })
        );
    }

    /// Five `i32` of a six-wide packet keep 20 of its 24 bytes.
    #[test]
    fn valid_count_pack_keeps_a_leading_part() {
        axes![Item = 5];

        assert_eq!(
            config_commit_valid_count_pack(CommitValidCountPackInput {
                in_packet: <m![Item # 6]>::to_value(),
                out_packet: <m![Item]>::to_value(),
                element_bits: 32,
            }),
            Ok(())
        );
    }

    /// The packet must be the kept bytes rounded up to one commit write, no wider.
    #[test]
    fn valid_count_pack_rejects_a_packet_wider_than_its_kept_bytes() {
        axes![Item = 5];

        assert_eq!(
            config_commit_valid_count_pack(CommitValidCountPackInput {
                in_packet: <m![Item # 8]>::to_value(),
                out_packet: <m![Item]>::to_value(),
                element_bits: 32,
            }),
            Err(CommitValidCountPackError::NotRounded {
                packet_bytes: 32,
                kept_bytes: 20,
            })
        );
    }

    /// A kept part that is not the packet's head is refused.
    #[test]
    fn valid_count_pack_rejects_another_axis() {
        axes![Item = 5, Other = 5];

        let in_packet = <m![Item # 6]>::to_value();
        let out_packet = <m![Other]>::to_value();
        assert_eq!(
            config_commit_valid_count_pack(CommitValidCountPackInput {
                in_packet: in_packet.clone(),
                out_packet: out_packet.clone(),
                element_bits: 32,
            }),
            Err(CommitValidCountPackError::NotLeading { in_packet, out_packet })
        );
    }

    /// The packed rows land back to back: the destination is the stream itself.
    #[test]
    fn packed_stream_fills_its_destination() {
        axes![Row = 8, Item = 5];

        assert_eq!(
            config_commit_packed(CommitPackedInput {
                in_time: <m![Row]>::to_value(),
                kept: <m![Item]>::to_value(),
                element: <m![Row, Item]>::to_value(),
                element_bits: 32,
            }),
            Ok(40)
        );
    }

    /// Packed rows cannot be transposed or spaced apart in DM.
    #[test]
    fn packed_stream_rejects_another_layout() {
        axes![Row = 8, Item = 5];

        for element in [<m![Item, Row]>::to_value(), <m![Row, Item # 6]>::to_value()] {
            assert!(matches!(
                config_commit_packed(CommitPackedInput {
                    in_time: <m![Row]>::to_value(),
                    kept: <m![Item]>::to_value(),
                    element,
                    element_bits: 32,
                }),
                Err(CommitValidCountPackError::NotStream { .. })
            ));
        }
    }

    /// The engine writes 8 bytes at a time, so a packed stream ends on a write.
    #[test]
    fn packed_stream_rejects_a_partial_write() {
        axes![Row = 3, Item = 5];

        assert_eq!(
            config_commit_packed(CommitPackedInput {
                in_time: <m![Row]>::to_value(),
                kept: <m![Item]>::to_value(),
                element: <m![Row, Item]>::to_value(),
                element_bits: 32,
            }),
            Err(CommitValidCountPackError::PartialWrite { bytes: 60 })
        );
    }
}
