//! Fetch size and masking: which hardware fetch width one Fetch Unit read may use, and which padding
//! cells the Fetch Adapter can fill.

use furiosa_mapping::{Mapping, MappingExt, PaddingKind};

use crate::verify::{BITS_PER_BYTE, FLIT_BYTES, SRAM_ACCESS_BYTES, length_from_bytes};

/// Which Fetch Unit is reading, and so which fetch sizes it may choose from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchContext {
    Main,
    Sub,
}

impl FetchContext {
    const MAIN_FETCH_SIZES: &'static [usize] = &[1, 2, 4, 8, 16, 32];
    const SUB_FETCH_SIZES: &'static [usize] = &[SRAM_ACCESS_BYTES];
    /// `i4` to `i32` is the one sub-context read whose width is not an access word.
    const SUB_I4_TO_I32_FETCH_SIZES: &'static [usize] = &[4];

    /// Fetch sizes this context offers, in input bytes.
    pub fn fetch_sizes(self, input_element_bits: usize, output_element_bits: usize) -> &'static [usize] {
        match self {
            Self::Main => Self::MAIN_FETCH_SIZES,
            Self::Sub if input_element_bits == 4 && output_element_bits == 32 => Self::SUB_I4_TO_I32_FETCH_SIZES,
            Self::Sub => Self::SUB_FETCH_SIZES,
        }
    }
}

fn fetch_volume(
    fetch_size: usize,
    input_element_bits: usize,
    output_element_bits: usize,
    volume_to_fetch: usize,
) -> Option<usize> {
    let volume = length_from_bytes(input_element_bits, fetch_size).ok()?;
    let network_bits = volume.checked_mul(output_element_bits)?;
    let access_bits = SRAM_ACCESS_BYTES * BITS_PER_BYTE;
    let fits_network = network_bits > 0
        && network_bits <= FLIT_BYTES * BITS_PER_BYTE
        && (fetch_size >= SRAM_ACCESS_BYTES || network_bits.is_multiple_of(access_bits));
    let tiles = volume_to_fetch > 0 && volume_to_fetch.is_multiple_of(volume);
    (fits_network && tiles).then_some(volume)
}

/// No fetch size this context offers can serve the read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "no legal {context:?} fetch size for {volume_to_fetch} element(s) of a \
     {input_element_bits}-bit read leaving {output_element_bits} bits wide"
)]
pub struct FetchVolumeError {
    pub context: FetchContext,
    pub input_element_bits: usize,
    pub output_element_bits: usize,
    pub volume_to_fetch: usize,
}

/// The widest fetch that can serve this read, in elements.
pub fn config_fetch_volume(
    context: FetchContext,
    input_element_bits: usize,
    output_element_bits: usize,
    volume_to_fetch: usize,
) -> Result<usize, FetchVolumeError> {
    context
        .fetch_sizes(input_element_bits, output_element_bits)
        .iter()
        .filter_map(|&fetch_size| fetch_volume(fetch_size, input_element_bits, output_element_bits, volume_to_fetch))
        .max()
        .ok_or(FetchVolumeError {
            context,
            input_element_bits,
            output_element_bits,
            volume_to_fetch,
        })
}

/// The cells the Fetch Adapter fills: in each span of the stream's innermost `span` elements, every
/// element from `valid` on, at the last trip of `chunk` (in every span when there is no `chunk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchMask {
    pub span: usize,
    pub valid: usize,
    pub chunk: Option<FetchMaskChunk>,
}

/// The stream axis whose last trip a [`FetchMask`] fills: its stride in stream elements, and trips.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchMaskChunk {
    pub stride: usize,
    pub trips: usize,
}

/// Why a fetch mask is not realizable on the Fetch Adapter.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FetchMaskError {
    /// The output stream is not the input stream with some fills made `#{0}`.
    #[error("fetch_mask only fills padding (`#` to `#{{0}}`): {filled} is not a fill of {stream}")]
    NotFill { stream: Mapping, filled: Mapping },
    /// The stream fills the padding of more than one axis.
    #[error("fetch_mask fills the padding of one axis, got {0} and {1}")]
    TwoAxes(Mapping, Mapping),
    /// The filled axis is not the stream's innermost axis, whole or as its `% n` digit with the
    /// matching `/ n` digit once in the stream.
    #[error(
        "fetch_mask fills the tail of the stream's innermost axis: {axis} must end the packet {packet}, \
         whole, or as its `% n` digit with its `/ n` digit once in the stream"
    )]
    NotInnermost { axis: Mapping, packet: Mapping },
    /// More than the last chunk of the filled axis is padding.
    #[error("fetch_mask fills the last of {trips} chunks of {span}: {live} live elements leave more padded")]
    BeyondLastChunk { live: usize, span: usize, trips: usize },
    /// The kept elements of a span exceed the adapter's 8-bit count of 4-bit units.
    #[error("the Fetch Adapter counts at most 255 nibbles a span: {valid} kept {element_bits}-bit elements need more")]
    TooWide { valid: usize, element_bits: usize },
}

/// Inputs used to configure a fetch mask: the stream before and after it.
pub struct FetchMaskInput {
    pub time: Mapping,
    pub packet: Mapping,
    pub out_time: Mapping,
    pub out_packet: Mapping,
    pub element_bits: usize,
}

/// The fill of the output stream's `#{0}` padding, `None` when it has none.
pub fn config_fetch_mask(input: FetchMaskInput) -> Result<Option<FetchMask>, FetchMaskError> {
    let FetchMaskInput {
        time,
        packet,
        out_time,
        out_packet,
        element_bits,
    } = input;
    if [(&time, &out_time), (&packet, &out_packet)]
        .into_iter()
        .any(|(before, after)| unfilled(before).normalize() != unfilled(after).normalize())
    {
        return Err(FetchMaskError::NotFill {
            stream: time.pair(packet),
            filled: out_time.pair(out_packet),
        });
    }

    let stream: Vec<&Mapping> = factors(&out_time).into_iter().chain(factors(&out_packet)).collect();
    let digits: Vec<(usize, Fill<'_>, Digit)> = stream
        .iter()
        .enumerate()
        .filter_map(|(position, factor)| filled_digit(factor).map(|(fill, digit)| (position, fill, digit)))
        .collect();
    let Some(&(_, fill, _)) = digits.first() else {
        return Ok(None);
    };
    if let Some(&(_, other, _)) = digits.iter().find(|(_, other, _)| other.axis != fill.axis) {
        return Err(FetchMaskError::TwoAxes(fill.axis.clone(), other.axis.clone()));
    }
    let Fill { live, padded, .. } = fill;
    let innermost = stream.len() - 1;
    let not_innermost = || FetchMaskError::NotInnermost {
        axis: fill.axis.clone(),
        packet: out_packet.clone(),
    };
    let (span, chunk) = match digits.as_slice() {
        [(position, _, Digit::Whole)] if *position == innermost => (padded, None),
        [(first, _, first_digit), (second, _, second_digit)] => {
            let (outer, inner, span) = match (first_digit, second_digit) {
                (Digit::Outer(outer), Digit::Inner(inner)) if outer == inner => (*first, *second, *inner),
                (Digit::Inner(inner), Digit::Outer(outer)) if outer == inner => (*second, *first, *inner),
                _ => return Err(not_innermost()),
            };
            if inner != innermost || !padded.is_multiple_of(span) {
                return Err(not_innermost());
            }
            let stride = stream[outer + 1..].iter().map(|factor| factor.size()).product();
            (
                span,
                Some(FetchMaskChunk {
                    stride,
                    trips: padded / span,
                }),
            )
        }
        _ => return Err(not_innermost()),
    };
    let trips = chunk.map_or(1, |chunk| chunk.trips);
    let valid = live
        .checked_sub((trips - 1) * span)
        .ok_or(FetchMaskError::BeyondLastChunk { live, span, trips })?;
    if valid * element_bits > u8::MAX as usize * 4 {
        return Err(FetchMaskError::TooWide { valid, element_bits });
    }
    Ok(Some(FetchMask { span, valid, chunk }))
}

/// How one stream factor reads a `#{0}`-padded axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Digit {
    Whole,
    /// `axis % n`
    Inner(usize),
    /// `axis / n`
    Outer(usize),
    /// Any other read, such as a middle digit.
    Other,
}

/// A `#{0}`-padded axis: the padding node, its live cells and its padded extent.
#[derive(Debug, Clone, Copy)]
struct Fill<'a> {
    axis: &'a Mapping,
    live: usize,
    padded: usize,
}

impl<'a> Fill<'a> {
    fn of(mapping: &'a Mapping) -> Option<Self> {
        match mapping {
            Mapping::Padding {
                inner,
                padding,
                kind: PaddingKind::Zero,
            } => Some(Self {
                axis: mapping,
                live: inner.size(),
                padded: *padding,
            }),
            _ => None,
        }
    }

    /// The outermost fill inside `mapping`.
    fn within(mapping: &'a Mapping) -> Option<Self> {
        Self::of(mapping).or_else(|| match mapping {
            Mapping::Padding { inner, .. }
            | Mapping::Stride { inner, .. }
            | Mapping::Modulo { inner, .. }
            | Mapping::Resize { inner, .. } => Self::within(inner),
            Mapping::Pair { left, right } => Self::within(left).or_else(|| Self::within(right)),
            Mapping::Symbol { .. } | Mapping::Broadcast { .. } => None,
        })
    }
}

/// The fill `factor` reads, and how.
fn filled_digit(factor: &Mapping) -> Option<(Fill<'_>, Digit)> {
    match factor {
        Mapping::Modulo { inner, modulo } => Fill::of(inner).map(|fill| (fill, Digit::Inner(*modulo))),
        Mapping::Stride { inner, stride } => Fill::of(inner).map(|fill| (fill, Digit::Outer(*stride))),
        _ => None,
    }
    .or_else(|| Fill::of(factor).map(|fill| (fill, Digit::Whole)))
    .or_else(|| Fill::within(factor).map(|fill| (fill, Digit::Other)))
}

/// The factors of a stream mapping, outermost first.
fn factors(mapping: &Mapping) -> Vec<&Mapping> {
    match mapping {
        Mapping::Pair { left, right } => factors(left).into_iter().chain(factors(right)).collect(),
        _ => vec![mapping],
    }
}

/// `mapping` with every `#{0}` fill forgotten to `#`: the stream a fetch reads before the Fetch
/// Adapter fills it.
pub fn unfilled(mapping: &Mapping) -> Mapping {
    match mapping {
        Mapping::Padding { inner, padding, kind } => {
            let kind = if *kind == PaddingKind::Zero {
                PaddingKind::Top
            } else {
                *kind
            };
            unfilled(inner).padding(*padding, kind)
        }
        Mapping::Stride { inner, stride } => unfilled(inner).stride(*stride),
        Mapping::Modulo { inner, modulo } => unfilled(inner).modulo(*modulo),
        Mapping::Resize { inner, resize } => unfilled(inner).resize(*resize),
        Mapping::Pair { left, right } => unfilled(left).pair(unfilled(right)),
        Mapping::Symbol { .. } | Mapping::Broadcast { .. } => mapping.clone(),
    }
}

#[cfg(test)]
mod tests {
    use furiosa_mapping::*;

    use super::*;

    #[test]
    fn candidates_require_whole_elements_a_legal_network_payload_and_tiling() {
        let cases = [
            ((4, 8, 32, 4), Some(4)),
            ((2, 8, 32, 4), Some(2)),
            ((1, 8, 32, 4), None),
            ((4, 8, 8, 4), None),
            ((8, 8, 8, 8), Some(8)),
            ((4, 4, 32, 8), Some(8)),
            ((1, 32, 32, 4), None),
            ((8, 32, 32, 4), Some(2)),
            ((32, 8, 32, 32), None),
            ((8, 8, 32, 4), None),
        ];
        for ((fetch_size, in_bits, out_bits, volume_to_fetch), expected) in cases {
            assert_eq!(
                fetch_volume(fetch_size, in_bits, out_bits, volume_to_fetch),
                expected,
                "{fetch_size} B, {in_bits}-bit -> {out_bits}-bit, tiling {volume_to_fetch}",
            );
        }
    }

    #[test]
    fn the_widest_serving_fetch_wins() {
        assert_eq!(config_fetch_volume(FetchContext::Main, 8, 32, 16), Ok(8));
        assert_eq!(config_fetch_volume(FetchContext::Main, 8, 32, 4), Ok(4));
    }

    #[test]
    fn reports_when_no_fetch_size_serves_the_read() {
        assert_eq!(
            config_fetch_volume(FetchContext::Main, 32, 32, 3),
            Err(FetchVolumeError {
                context: FetchContext::Main,
                input_element_bits: 32,
                output_element_bits: 32,
                volume_to_fetch: 3,
            })
        );
    }

    axes![A = 63, B = 92, C = 60, R = 4];

    fn mask<Time: M, Packet: M, OutTime: M, OutPacket: M>(
        element_bits: usize,
    ) -> Result<Option<FetchMask>, FetchMaskError> {
        config_fetch_mask(FetchMaskInput {
            time: Time::to_value(),
            packet: Packet::to_value(),
            out_time: OutTime::to_value(),
            out_packet: OutPacket::to_value(),
            element_bits,
        })
    }

    /// A packet padded 63 -> 64 keeps 63 elements of every span.
    #[test]
    fn fills_the_tail_of_a_padded_packet() {
        assert_eq!(
            mask::<m![R], m![A # 64], m![R], m![A #{0} 64]>(8),
            Ok(Some(FetchMask {
                span: 64,
                valid: 63,
                chunk: None
            }))
        );
    }

    /// `B # 96` read as three chunks of 32 keeps 28 of the last chunk, wherever the chunk digit sits.
    #[test]
    fn fills_the_last_chunk_of_a_split_axis() {
        assert_eq!(
            mask::<m![R, B # 96 / 32], m![B # 96 % 32], m![R, B #{0} 96 / 32], m![B #{0} 96 % 32]>(8),
            Ok(Some(FetchMask {
                span: 32,
                valid: 28,
                chunk: Some(FetchMaskChunk { stride: 32, trips: 3 }),
            }))
        );
        assert_eq!(
            mask::<m![B # 96 / 32, R], m![B # 96 % 32], m![B #{0} 96 / 32, R], m![B #{0} 96 % 32]>(8),
            Ok(Some(FetchMask {
                span: 32,
                valid: 28,
                chunk: Some(FetchMaskChunk { stride: 128, trips: 3 }),
            }))
        );
    }

    #[test]
    fn a_stream_without_fills_needs_no_mask() {
        assert_eq!(mask::<m![R], m![A # 64], m![R], m![A # 64]>(8), Ok(None));
    }

    #[test]
    fn refuses_a_change_other_than_a_fill() {
        assert!(matches!(
            mask::<m![R], m![A # 64], m![1], m![R, A #{0} 64]>(8),
            Err(FetchMaskError::NotFill { .. })
        ));
    }

    #[test]
    fn refuses_fills_of_two_axes() {
        assert!(matches!(
            mask::<m![R # 8], m![A # 64], m![R #{0} 8], m![A #{0} 64]>(8),
            Err(FetchMaskError::TwoAxes(..))
        ));
    }

    #[test]
    fn refuses_a_fill_outside_the_innermost_axis() {
        assert!(matches!(
            mask::<m![A # 64], m![R], m![A #{0} 64], m![R]>(8),
            Err(FetchMaskError::NotInnermost { .. })
        ));
    }

    #[test]
    fn refuses_padding_beyond_the_last_chunk() {
        assert_eq!(
            mask::<m![C # 96 / 32], m![C # 96 % 32], m![C #{0} 96 / 32], m![C #{0} 96 % 32]>(8),
            Err(FetchMaskError::BeyondLastChunk {
                live: 60,
                span: 32,
                trips: 3,
            })
        );
    }

    /// 63 `bf16` take 252 of the 255 nibbles a span counts; 63 `f32` take 504.
    #[test]
    fn refuses_a_span_wider_than_the_count() {
        assert!(mask::<m![R], m![A # 64], m![R], m![A #{0} 64]>(16).is_ok());
        assert_eq!(
            mask::<m![R], m![A # 64], m![R], m![A #{0} 64]>(32),
            Err(FetchMaskError::TooWide {
                valid: 63,
                element_bits: 32
            })
        );
    }
}
