//! Driver-channel submission and completion; descriptors remain owned by the transfer queue.

use std::collections::BTreeMap;

use arrayvec::ArrayVec;
use io_uring::squeue::Entry;

use super::engine::Engine;
use super::{Channel, Command, Ring};
use crate::driver::kernel::Delegate;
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
        channels: Channels,
    },
    #[cfg(test)]
    Fake(fake::Fake),
}

impl Transport {
    /// `chips`' channels, delegated to the SoC for the PEs in `delegate` when given and every chip
    /// can, else held here.
    pub(crate) fn open(chips: impl IntoIterator<Item = u8>, delegate: Option<u8>) -> Result<Self> {
        let chips = chips.into_iter().collect::<Vec<_>>();
        let delegates = match delegate {
            Some(pes) => (chips.iter())
                .map(|&chip| Ok(Delegate::open(chip, pes)?.map(|delegate| (chip, delegate))))
                .collect::<Result<Option<_>>>()?,
            None => None,
        };
        let channels = match delegates {
            Some(delegates) => Channels::Delegated(delegates),
            None => Channels::Held(
                (chips.into_iter())
                    .map(|chip| {
                        let open = (0..4)
                            .map(|channel| Channel::open(chip, channel))
                            .collect::<Result<_>>()?;
                        Ok((chip, Held { open, next: [0; 2] }))
                    })
                    .collect::<Result<_>>()?,
            ),
        };
        let ring = Ring::open(super::queue::DEPTH, channels.delegated())
            .map_err(|why| Error::Device(format!("opening io_uring: {why}")))?;
        Ok(Self::Driver { ring, channels })
    }

    /// Whether the SoC holds the channels.
    pub(crate) fn delegated(&self) -> bool {
        match self {
            Self::Driver { channels, .. } => channels.delegated(),
            #[cfg(test)]
            Self::Fake(_) => false,
        }
    }
}

impl Engine for Transport {
    type Command = Command;

    /// Takes all of `commands` or, when the ring has no room for them, none.
    fn submit<'a>(&mut self, commands: impl Iterator<Item = (u64, &'a Command)>) -> Result<usize> {
        match self {
            Self::Driver { ring, channels } => {
                let entries = commands
                    .map(|(tag, command)| (tag, channels.encode(command, tag)))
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

/// Every chip's channels, by whether the host holds them: all chips alike.
pub(crate) enum Channels {
    /// Each chip's channels 0 to 3, opened here; each command names one.
    Held(BTreeMap<u8, Held>),
    /// The channels are the SoC's: commands go in without one and the SoC assigns it.
    Delegated(BTreeMap<u8, Delegate>),
}

/// One chip's channels 0 to 3, and for each direction the one of its pair the last command took.
pub(crate) struct Held {
    open: Vec<Channel>,
    next: [usize; 2],
}

impl Channels {
    /// The entry that moves `command` as `tag`; held channels alternate within each direction.
    fn encode(&mut self, command: &Command, tag: u64) -> Entry {
        let chip = command.chip();
        match self {
            Self::Held(chips) => {
                let Held { open, next } = chips.get_mut(&chip).expect("validated DMA chip");
                let direction = command.direction() as usize;
                let next = &mut next[direction];
                *next ^= 1;
                command.encode(&open[direction * 2 + *next], tag)
            }
            Self::Delegated(chips) => command.encode_delegated(&chips[&chip], tag),
        }
    }

    fn delegated(&self) -> bool {
        matches!(self, Self::Delegated(_))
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
