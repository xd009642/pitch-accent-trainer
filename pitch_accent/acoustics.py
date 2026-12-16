"""CPU acoustic features, speech-to-template alignment and F0 measurement."""

import io
import subprocess
import wave

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .reference import template

RATE = 16000
HOP = 160
STEP = HOP / RATE
MAX_SECONDS = 15


def decode(data):
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "pipe",
                "-i",
                "pipe:0",
                "-map",
                "0:a:0",
                "-t",
                str(MAX_SECONDS + 1),
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=data,
            capture_output=True,
            check=True,
            timeout=15,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Install FFmpeg to decode recordings.") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError(
            "Could not read audio. Try a WAV, WebM, Ogg, or M4A recording."
        ) from exc
    audio = np.frombuffer(result.stdout, dtype="<f4")
    if len(audio) > RATE * MAX_SECONDS:
        raise ValueError(f"Record up to {MAX_SECONDS} seconds at a time.")
    if len(audio) < RATE // 8 or not np.isfinite(audio).all():
        raise ValueError("Record at least one short word clearly.")
    return audio


def trim(audio):
    # Weight the speech bands to keep DC settling and handling rumble out of VAD.
    filtered = np.diff(audio, prepend=audio[0])
    frames = sliding_window_view(filtered, 2 * HOP)[::HOP]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    peak = np.quantile(rms, 0.90)
    candidate = rms > max(peak * 0.21, 0.0005)
    # Require support for activity over 50 ms to exclude isolated clicks.
    active = np.flatnonzero(
        candidate & (np.convolve(candidate, np.ones(5), mode="same") >= 4)
    )
    if active.size < 5:
        raise ValueError(
            "Too little speech was detected. Try speaking closer to the microphone."
        )
    start = max(0, (active[0] - 2) * HOP)
    end = min(len(audio), (active[-1] + 4) * HOP)
    return audio[start:end], start / RATE


def pcm_wav(audio, rate):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(
            np.clip(np.round(audio * 32768), -32768, 32767).astype("<i2").tobytes()
        )
    return buffer.getvalue()


def resample_template(audio, rate):
    # Use the same decoder/resampler as microphone recordings.
    return decode(pcm_wav(audio, rate))


def mfcc(audio):
    n_fft, width, bands = 512, 400, 26
    emphasized = np.diff(audio, prepend=0) + 0.03 * np.pad(audio[:-1], (1, 0))
    frames = sliding_window_view(np.pad(emphasized, width // 2), width)[::HOP]
    power = np.abs(np.fft.rfft(np.hanning(width) * frames, n=n_fft)) ** 2
    edges = 700 * np.expm1(
        np.linspace(np.log1p(80 / 700), np.log1p(7600 / 700), bands + 2)
    )
    freqs = np.fft.rfftfreq(n_fft, 1 / RATE)
    up = (freqs - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - freqs) / (edges[2:] - edges[1:-1])[:, None]
    filters = np.maximum(0, np.minimum(up, down))
    dct = np.cos(np.pi / bands * np.arange(1, 14)[:, None] * (np.arange(bands) + 0.5))
    cepstra = np.log(np.maximum(power @ filters.T, 1e-7)) @ dct.T
    centered = cepstra - np.mean(cepstra, axis=0)
    delta = np.gradient(centered, axis=0)
    energy = np.log(np.maximum(np.sqrt(np.sum(power, axis=1)), 1e-4))
    energy -= np.quantile(energy, 0.85)
    return np.column_stack((centered / 10, delta / 13, np.clip(energy, -5, 2) * 0.75))


def warp(reference, recorded):
    # The horizontal move absorbs extra recorded time, including pauses. The
    # vertical move compresses a template when a sound is produced very quickly.
    squared = (
        np.sum(reference**2, axis=1)[:, None]
        + np.sum(recorded**2, axis=1)
        - 2 * reference @ recorded.T
    )
    costs = np.sqrt(np.maximum(squared, 0))
    n, m = costs.shape
    previous = np.full(m + 1, np.inf)
    previous[0] = 0
    steps = np.empty((n, m), dtype=np.uint8)
    for i, row in enumerate(costs):
        diagonal = previous[:-1] + row
        vertical = previous[1:] + 0.85 * row + 1.1
        # A run of horizontal moves from k to j costs prefix[j] - prefix[k].
        # Taking the best row entry k <= j is therefore a running minimum.
        prefix = np.cumsum(0.65 * row + 0.65)
        entry = np.minimum(diagonal, vertical) - prefix
        best = np.minimum.accumulate(entry)
        steps[i] = np.where(entry > best, 1, np.where(diagonal <= vertical, 0, 2))
        previous[0] = np.inf
        previous[1:] = best + prefix
    mapping = np.empty(n, dtype=int)
    i, j = n - 1, m - 1
    while i >= 0:
        mapping[i] = j
        step = steps[i, j]
        i -= step != 1
        j -= step != 2
    return mapping * STEP


def align(audio, mora):
    reference, rate, template_edges = template(mora)
    ref = resample_template(reference, rate)[: round(template_edges[-1] * RATE) + 1]
    target, offset = trim(audio)
    # Align in speech time. An arbitrarily long pause has no counterpart
    # in the template and otherwise attracts entire low-energy mora.
    emphasized = np.diff(target, prepend=target[0])
    frames = sliding_window_view(emphasized, HOP)[::HOP]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    threshold = max(np.quantile(rms, 0.85) * 0.13, 0.00035)
    edges = np.flatnonzero(np.diff(np.r_[False, rms < threshold, False]))
    # Compute features on the original timeline. Joining the waveform first
    # would create artificial transitions right at the phrase boundaries.
    recorded = mfcc(target)
    keep = np.ones(len(recorded), dtype=bool)
    pauses = []
    removed = 0
    for first, last in edges.reshape(-1, 2):
        if last - first >= 18:
            keep[first:last] = False
            pauses.append(((first - removed) * STEP, (last - first) * STEP))
            removed += last - first

    mapping = warp(mfcc(ref), recorded[keep])
    mapped = np.interp(template_edges, np.arange(len(mapping)) * STEP, mapping)
    # A speech-time cut has two recording times. Snap the nearest boundary
    # to the cut so replay cannot straddle a long pause.
    spans = np.column_stack((mapped[:-1], mapped[1:]))
    elapsed = 0
    previous = None
    for cut, duration in pauses:
        index = int(np.argmin(abs(mapped - cut)))
        if index and index != previous:
            spans[index - 1, 1] = cut + elapsed
        if index < len(mora):
            spans[index, 0] = cut + elapsed
            spans[index:] += duration
        elapsed += duration
        previous = index
    spans += offset
    stretch = (len(target) / RATE) / (template_edges[-1] - template_edges[0])
    return spans, stretch


def lag_differences(frames, comparison):
    """Sum squared differences from the initial window at every positive lag."""
    width = frames.shape[1]
    longest = width - comparison
    # ||x-y||² = ||x||² + ||y||² - 2<x,y>. Only lags with full window
    # overlap are used, so an FFT at least as wide as the frame suffices.
    n_fft = 1 << (width - 1).bit_length()
    base = np.fft.rfft(frames[:, :comparison], n_fft)
    cross = np.fft.irfft(np.fft.rfft(frames, n_fft) * base.conj(), n_fft)
    energy = np.cumsum(frames**2, axis=1)
    original = energy[:, comparison - 1 : comparison]
    shifted = energy[:, comparison:] - energy[:, :longest]
    return np.maximum(original + shifted - 2 * cross[:, 1 : longest + 1], 0)


def _yin_differences(audio, longest):
    """Normalized differences at every lag, for frames above the level gate."""
    comparison = 384
    width = comparison + longest
    # Attenuate handling rumble and upper harmonics before comparing periods.
    frequencies = np.fft.rfftfreq(len(audio), 1 / RATE)
    band = -np.expm1(-((frequencies / 55) ** 2)) * np.exp(
        -0.5 * (frequencies / 650) ** 2
    )
    signal = np.fft.irfft(np.fft.rfft(audio) * band, n=len(audio))
    padded = np.pad(signal, (width // 2, width - width // 2))
    frames = sliding_window_view(padded, width)[::HOP]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = np.flatnonzero(rms >= max(float(np.quantile(rms, 0.90)) * 0.06, 0.00007))
    diffs = lag_differences(frames[active], comparison)
    normalized = (
        diffs * np.arange(1, longest + 1) / np.maximum(diffs.cumsum(axis=1), 1e-12)
    )
    return len(frames), active, normalized


def _sequence_pitch(audio, floor, ceiling):
    # Include both neighbors when refining a minimum at the pitch floor.
    n, active, normalized = _yin_differences(audio, int(RATE / floor) + 2)
    row, lag = np.where(
        (normalized[:, 1:-1] < normalized[:, :-2])
        & (normalized[:, 1:-1] <= normalized[:, 2:])
        & (normalized[:, 1:-1] < 0.35)
    )
    lag += 1
    a, b, c = (normalized[row, lag + offset] for offset in (-1, 0, 1))
    hz = RATE / (lag + 1 + 0.5 * (a - c) / (a - 2 * b + c))
    valid = (hz >= floor) & (hz <= ceiling)
    return _sequence(n, active[row[valid]], hz[valid], b[valid])


def _sequence(n, frames, hz, dip):
    if not frames.size:
        return np.zeros(n)
    # Local minima arrive in increasing lag order. Reserve state zero for
    # unvoiced, then pack only the candidates present in each frame.
    counts = np.bincount(frames, minlength=n)
    ranks = 1 + np.arange(len(frames)) - np.repeat(counts.cumsum() - counts, counts)
    shape = (n, counts.max() + 1)
    log_hz = np.zeros(shape)
    log_hz[frames, ranks] = np.log2(hz)
    cost = np.full(shape, np.inf)
    cost[:, 0] = 0
    # A pure tone also fits multiples of its period. Prefer the shortest
    # period unless the longer one has a better fit or temporal support.
    octaves = log_hz[frames, 1] - log_hz[frames, ranks]
    cost[frames, ranks] = dip + 0.045 * octaves - 0.32
    switch = 0.12
    # A short falling vowel can move 60 cents per hop. Charging every
    # such step can make even a coherent glide lose to the unvoiced path.
    # Cap the cost at breaking and restarting voicing. A real sustained
    # register change should be able to outweigh a single jump.
    distance = np.abs(log_hz[1:, :, None] - log_hz[:-1, None, :])
    transition = np.minimum(1.3 * np.maximum(distance - 0.05, 0), 2 * switch)
    transition[:, :, 0] = switch
    transition[:, 0, :] = switch
    transition[:, 0, 0] = 0
    cost[0, 1:] += switch
    cost[-1, 1:] += switch
    back = np.empty(shape, dtype=np.intp)
    for t in range(1, n):
        paths = transition[t - 1] + cost[t - 1]
        back[t] = paths.argmin(axis=1)
        cost[t] += paths.min(axis=1)
    best = np.empty(n, dtype=np.intp)
    best[-1] = cost[-1].argmin()
    for t in range(n - 1, 0, -1):
        best[t - 1] = back[t, best[t]]
    values = log_hz[np.arange(n), best]
    adjacent = np.abs(np.diff(values)) < np.log2(1.35)
    supported = np.r_[False, adjacent] | np.r_[adjacent, False]
    return np.where((best != 0) & supported, np.exp2(values), 0)


def load_praat():
    """Keep the native Praat dependency optional for sequence-only practice."""
    try:
        import parselmouth
    except ImportError as exc:
        raise RuntimeError(
            "Install praat-parselmouth in the practice environment to enable Praat recovery."
        ) from exc
    return parselmouth


def praat_pitch(audio, floor=65, ceiling=450):
    parselmouth = load_praat()
    pitch = parselmouth.Sound(audio, sampling_frequency=RATE).to_pitch_ac(
        time_step=STEP, pitch_floor=floor, pitch_ceiling=ceiling
    )
    # Praat centers its first full analysis window inside the recording.
    # Nearest-neighbor sampling preserves gaps and leaves the edges unvoiced.
    times = np.arange(len(audio) // HOP + 1) * STEP
    f0 = np.zeros(len(times))
    first = round(pitch.x1 / STEP)
    f0[first : first + pitch.n_frames] = pitch.selected_array["frequency"]
    return times, f0


def _recover_edges(hz, other):
    # Require support within 30 ms and one semitone. Only the original
    # sequence can support a new frame, so extensions cannot propagate.
    windows = sliding_window_view(np.pad(hz, 3), 7)
    tolerance = 2 ** (1 / 12)
    agrees = (windows >= other[:, None] / tolerance) & (
        windows <= other[:, None] * tolerance
    )
    extend = (other > 0) & (hz == 0) & agrees.any(axis=1)
    return np.where(extend, other, hz)


def pitch_tracks(audio, floor=65, ceiling=450, *, praat=False):
    """Keep onset evidence separate from optional extensions at voicing edges."""
    primary = _sequence_pitch(audio, floor, ceiling)
    times = np.arange(len(primary)) * STEP
    f0 = primary
    if praat:
        _, other = praat_pitch(audio, floor, ceiling)
        f0 = _recover_edges(f0, other)
    return times, primary, f0


def pitch_track(audio, floor=65, ceiling=450, *, praat=False):
    """Track a sequence of YIN minima, optionally recovering nearby voiced frames."""
    times, _, f0 = pitch_tracks(audio, floor, ceiling, praat=praat)
    return times, f0


def _yin(audio, floor, ceiling, threshold):
    """Independent frame estimates for the short-vowel second pass.

    A second sequence pass could discard the same weak endpoints. The caller
    checks these against a continuous voiced core before accepting them.
    """
    shortest = int(RATE / ceiling)
    n, active, differences = _yin_differences(audio, int(RATE / floor))
    time = np.arange(n) * STEP
    values = np.zeros(n)
    for i, normalized in zip(active, differences, strict=True):
        minima = (
            np.flatnonzero(
                (normalized[1:-1] < normalized[:-2])
                & (normalized[1:-1] <= normalized[2:])
            )
            + 1
        )
        candidates = minima[(minima + 1 >= shortest) & (normalized[minima] < threshold)]
        if candidates.size:
            index = candidates[0]
            # A dominant second harmonic can produce an early eligible dip.
            # Prefer its octave-lower candidate only with materially better
            # periodicity, which protects a clean high note against halving.
            octave_lags = candidates[
                np.abs((candidates + 1) / (index + 1) - 2.0) < 0.10
            ]
            if octave_lags.size:
                octave = octave_lags[np.argmin(normalized[octave_lags])]
                short_fit = normalized[index]
                long_fit = normalized[octave]
                if short_fit - long_fit > 0.04 and long_fit < 0.5 * short_fit:
                    index = octave
            a, b, d = normalized[index - 1 : index + 2]
            correction = (a - d) / (2 * (a - 2 * b + d))
            values[i] = RATE / (index + 1 + correction)
    # Require an adjacent estimate in the same register. This rejects isolated
    # octave errors at voice onsets while permitting sustained register changes.
    small = np.minimum(values[1:], values[:-1])
    large = np.maximum(values[1:], values[:-1])
    adjacent = (small > 0) & (large < 1.35 * small)
    values[~(np.r_[False, adjacent] | np.r_[adjacent, False])] = 0
    return time, values


def short_vowel_pitches(audio, times, f0, spans):
    """Measure two parts of one vowel when its only voicing straddles the CTC cut."""
    cut = np.searchsorted(times, spans[0, 1] - 1e-9)
    # A short glide can lose its edges to YIN's periodicity threshold. Allow
    # at most two less periodic frames around four consecutive strong ones.
    # Never bridge an internal gap or use the same estimate for both beats.
    relaxed = None
    for mid in (cut, cut + 1, cut - 1):
        if mid < 3 or mid + 3 > len(f0):
            continue
        if times[mid - 3] < spans[0, 0] or times[mid + 2] >= spans[1, 1]:
            continue
        window = slice(mid - 3, mid + 3)
        strong = f0[window]
        voiced = np.flatnonzero(strong)
        if len(voiced) < 4 or np.any(np.diff(voiced) != 1):
            continue
        values = strong.copy()
        if len(voiced) < 6:
            if relaxed is None:
                _, relaxed = _yin(audio, 65, 450, 0.35)
            values[strong == 0] = relaxed[window][strong == 0]
        if np.any(values <= 0) or np.any(np.abs(np.diff(np.log2(values))) > 1.5 / 12):
            continue
        f0[window] = values
        spans[0, 1] = spans[1, 0] = times[mid]
        return [float(np.median(values[:3])), float(np.median(values[3:]))]
    return [None, None]


def mora_pitches(time, f0, spans, mora):
    result = []
    for kana, (start, end) in zip(mora, spans, strict=True):
        # Consonants and boundaries can borrow periodicity from adjacent vowels.
        # Prefer the middle/later voiced region of a mora and exclude closures.
        within = (time >= start + 0.30 * (end - start)) & (time < end - 0.012)
        voiced = f0[within & (f0 > 0)]
        result.append(
            float(np.median(voiced)) if kana != "っ" and voiced.size >= 3 else None
        )
    return result


def final_voicing_end(time, f0, end):
    """Follow a voiced run touching an early CTC endpoint, without crossing a pause."""
    # A pitch window spans about 40 ms. Allow that much onset uncertainty,
    # then follow only consecutive voiced frames, for less than a phrase gap.
    first = np.searchsorted(time, end)
    limit = np.searchsorted(time, end + 0.18)
    voiced = np.flatnonzero(f0[first:limit] > 0) + first
    if not voiced.size or time[voiced[0]] > end + 0.04:
        return end
    breaks = np.flatnonzero(np.diff(voiced) > 1)
    last = voiced[breaks[0]] if breaks.size else voiced[-1]
    return float(time[last])


def contour(times, f0, spans, pitches):
    """Retain within-mora motion. Empty bins have no pitch, including across pauses."""
    bins = []
    durations = []
    for start, end in spans:
        left, right = np.searchsorted(times, [start, end])
        frames = f0[left:right]
        parts = []
        for sample in np.array_split(frames, 4):
            voiced = sample[sample > 0]
            parts.append(round(float(np.median(voiced)), 2) if voiced.size else None)
        bins.append(parts)
        durations.append(round(float(end - start), 4))
    return dict(bins=bins, durations=durations, pitches=pitches)
