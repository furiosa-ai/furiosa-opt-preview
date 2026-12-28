//! Driver-channel submission and completion; descriptors remain owned by the transfer queue.

use std::collections::BTreeMap;

use arrayvec::ArrayVec;

use super::engine::Engine;
use super::{Channel, Command, Direction, Ring};
use crate::{Error, Result};

#[cfg_attr(
    test,
    expect(
        clippy::large_enum_variant,
        reason = "only tests add the small fake variant; production keeps the driver inline"
    )
)]
pub(crate) enum Transport {
    Driver {
        ring: Ring,
        channels: BTreeMap<u8, Channels>,
    },
    #[cfg(test)]
    Fake(fake::Fake),
}

impl Transport {
    pub(crate) fn open(chips: impl IntoIterator<Item = u8>, depth: u32) -> Result<Self> {
        let channels = chips
            .into_iter()
            .map(|chip| {
                let open = (0..4)
                    .map(|channel| Channel::open(chip, channel))
                    .collect::<Result<_>>()?;
                Ok((chip, Channels { open, next: [0; 2] }))
            })
            .collect::<Result<_>>()?;
        let ring = Ring::open(depth).map_err(|why| Error::Device(format!("opening io_uring: {why}")))?;
        Ok(Self::Driver { ring, channels })
    }
}

impl Engine for Transport {
    type Command = Command;

    /// Takes all of `commands` or, when the ring has no room for them, none.
    fn submit<'a>(&mut self, commands: impl Iterator<Item = (u64, &'a Command)>) -> Result<usize> {
        match self {
            Self::Driver { ring, channels } => {
                let entries = commands
                    .map(|(tag, command)| {
                        let channels = channels.get_mut(&command.chip()).expect("validated DMA chip");
                        (tag, command.encode(channels.select(command.direction()), tag))
                    })
                    .collect::<ArrayVec<_, { super::queue::DEPTH as usize }>>();
                ring.submit(entries.iter().map(|(tag, entry)| (*tag, entry)))
            }
            #[cfg(test)]
            Self::Fake(fake) => fake.submit(commands),
        }
    }

    fn complete(&mut self, done: impl FnMut(u64, Result<()>)) -> Result<()> {
        match self {
            Self::Driver { ring, .. } => ring.complete(done),
            #[cfg(test)]
            Self::Fake(fake) => {
                fake.complete(done);
                Ok(())
            }
        }
    }
}

pub(crate) struct Channels {
    open: Vec<Channel>,
    next: [usize; 2],
}

impl Channels {
    /// Each direction alternates between its two reserved channels.
    fn select(&mut self, direction: Direction) -> &Channel {
        let next = &mut self.next[direction as usize];
        *next ^= 1;
        &self.open[direction as usize * 2 + *next]
    }
}

#[cfg(test)]
pub(crate) mod fake {
    use std::collections::{BTreeMap, VecDeque};
    use std::io;
    use std::sync::{Arc, Mutex};

    use crate::driver::dma::{Command, Direction};
    use crate::driver::kernel::Segment;
    use crate::{Error, Result};

    #[derive(Clone, Default)]
    pub(crate) struct Fake(Arc<Mutex<State>>);

    #[derive(Default)]
    struct State {
        pending: BTreeMap<u64, Move>,
        answers: VecDeque<(u64, io::Result<i32>)>,
        failure: Option<Error>,
    }

    /// What a published command moves, and on which chip.
    #[derive(Clone, Copy)]
    pub(crate) struct Move {
        pub(crate) chip: u8,
        pub(crate) direction: Direction,
        pub(crate) segment: Segment,
    }

    impl Fake {
        pub(super) fn submit<'a>(&mut self, commands: impl Iterator<Item = (u64, &'a Command)>) -> Result<usize> {
            let mut state = self.0.lock().unwrap();
            if let Some(error) = state.failure.take() {
                return Err(error);
            }
            let mut count = 0;
            for (tag, command) in commands {
                let moved = Move {
                    chip: command.chip(),
                    direction: command.direction(),
                    segment: command.segment(),
                };
                let published = state.pending.insert(tag, moved);
                assert!(published.is_none(), "a DMA command is published once");
                count += 1;
            }
            Ok(count)
        }

        pub(crate) fn fail(&self, error: Error) {
            self.0.lock().unwrap().failure = Some(error);
        }

        pub(crate) fn pending(&self) -> Vec<u64> {
            self.0.lock().unwrap().pending.keys().copied().collect()
        }

        /// The published commands awaiting an answer, by tag.
        pub(crate) fn moves(&self) -> BTreeMap<u64, Move> {
            self.0.lock().unwrap().pending.clone()
        }

        pub(crate) fn respond(&self, tag: u64, result: io::Result<i32>) {
            let mut state = self.0.lock().unwrap();
            assert!(
                state.pending.remove(&tag).is_some(),
                "only a published DMA command can answer"
            );
            state.answers.push_back((tag, result));
        }

        pub(super) fn complete(&mut self, mut done: impl FnMut(u64, Result<()>)) {
            for (tag, result) in self.0.lock().unwrap().answers.drain(..) {
                done(
                    tag,
                    result
                        .map(drop)
                        .map_err(|error| Error::Device(format!("DMA command failed: {error}"))),
                );
            }
        }
    }
}
