"""Module to generate the signals from the Prolific groups"""
from __future__ import annotations

import hydra
import gc
import json
import string
import soundfile as sf
import numpy as np
import logging
import sofar

from pathlib import Path
from omegaconf import DictConfig
from tqdm.auto import tqdm
from scipy.signal import convolve

from clarity.utils.audiogram import Audiogram
from clarity.evaluator.msbg.msbg import Ear
from clarity.data.HOA_tools_cec2 import ambisonic_convolve
from clarity.utils.signal_processing import resample

logging.disable(logging.CRITICAL)
logger = logging.getLogger(__name__)

# =========================
# Utils
# =========================

def ensure_sr(x: np.ndarray, sr_in: int, sr_target:int)-> np.ndarray:
    """Function to resample signal to the target sampling rate."""
    return resample(x, sr_in, sr_target) if sr_in != sr_target else x


def normalize_to_target_spl(audio:np.ndarray, target_spl:float=70.0, reference_spl:float=120.0) -> np.ndarray:
    """
    Normalizes the given audio signal to match a target sound pressure level (SPL).

    This function adjusts the amplitude of an audio signal such that its sound pressure
    level matches the specified target SPL. The reference SPL determines the baseline
    against which the computation starts. The normalization ensures the signal adheres
    to the desired loudness standard.

    :param audio: The input audio signal represented as a NumPy array. It can be a
        single or multi-dimensional array where each element represents the amplitude
        of the audio signal.
    :param target_spl: The target sound pressure level (in decibels) to which the
        audio will be normalized. Defaults to 70.0.
    :param reference_spl: The reference sound pressure level (in decibels) that serves
        as a baseline for SPL adjustment. Defaults to 120.0.
    :return: A NumPy array representing the normalized audio signal.
    """
    # RMS signal
    rms = np.sqrt(np.mean(audio**2))
    # work on mean RMS across channels
    rms = np.mean(rms) if np.ndim(rms) > 0 else rms

    dB = 20 * np.log10(rms + 1e-8) + reference_spl
    fac = 10 ** ((target_spl - dB) / 20.0)
    return audio * fac


def apply_fade(audio, sr, fade_in_ms, fade_out_ms):
    """
        Apply fade-in and fade-out to an audio signal.

        Parameters:
            audio (np.ndarray): Audio signal (1D or 2D NumPy array).
            sr (int): Sampling rate in Hz.
            fade_in_duration (float): Duration of fade-in in milliseconds.
            fade_out_duration (float): Duration of fade-out in milliseconds.

        Returns:
            np.ndarray: Faded audio signal.
        """
    n = audio.shape[0]

    fi = int(sr * fade_in_ms / 1000)
    fo = int(sr * fade_out_ms / 1000)

    env = np.ones(n)

    if fi > 0:
        env[:fi] = np.linspace(0, 1, fi)
    if fo > 0:
        env[-fo:] = np.linspace(1, 0, fo)

    return audio * env[:, None] if audio.ndim > 1 else audio * env


def load_excerpt(path, start, end):
    audio, sr = sf.read(path)
    audio = audio.astype(np.float32)
    return audio[int(start * sr):int(end * sr)], sr


def get_angle(angles_dict: dict, a: int, b: int) -> int:
    """
    Fetches the angle between two specified sources from a dictionary of angles.
    The function retrieves an angle based on source identifiers `a` and `b`.
    It calculates the key while preserving the order of the sources,
    then looks up the dictionary for the corresponding angle value. If the
    angle is not found, a `ValueError` is raised. The function also adjusts
    the sign of the angle depending on the order of the source identifiers.

    :param angles_dict: A dictionary containing angles indexed by formatted key strings.
    :param a: An integer representing the first source identifier.
    :param b: An integer representing the second source identifier.
    :return: The angle value as an integer. The angle is adjusted to have a negative
        value if the input source identifiers' order differs from the key's order.
    :raises ValueError: If the angle key for the sources is not found in the dictionary.
    """
    a = f"src{a}"
    b = f"src{b}"

    key = tuple(sorted((a, b)))
    key_str = f"{key[0]}-{key[1]}"

    if key_str not in angles_dict:
        raise ValueError(f"Missing angle {a}-{b}")

    angle = angles_dict[key_str]
    return angle if (a, b) == key else -angle


def load_beep_dict(file_path:str|Path) -> dict:
    """
    Loads a BEEP pronunciation dictionary file into memory. A BEEP dictionary maps words
    to their phonetic representations. The function processes each line in the provided
    file, skipping over comments and empty lines, and creates a dictionary mapping words
    to their phonetic transcriptions.

    :param file_path: The path to the BEEP dictionary file. Can be provided as a string
        or a Path object.
    :return: A dictionary where keys are words (lowercased) and values are their
        corresponding phonetic transcriptions.
    :rtype: dict
    """
    known_words = dict()
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                if "\t" in line:
                    word, phonetic = line.strip().split("\t", 1)
                else:
                    word, phonetic = line.strip().split(" ", 1)
                known_words[word.strip().lower()] = phonetic.strip()
                if word[-1] == ".":
                    known_words[word.strip().replace(".", "").lower()] = (
                        phonetic.strip()
                    )

    return known_words
# =========================
# Metadata
# =========================

def build_metadata(scene, dictionary):
    phrase = scene["transcription"].lower().strip()
    phrase = phrase.translate(str.maketrans("", "", string.punctuation))

    phonetic = " ".join(
        dictionary.get(w, w).replace(" ", "-")
        for w in phrase.split()
    )

    return {
        "scene_id": scene["scene_id"],
        "set": scene.get("set", ""),
        "group_id": scene["group_id"],
        "track_id": scene["track_id"],
        "phrase_id": scene["phrase_id"],
        "filepath": f"{scene['filepath']}.flac",
        "start": scene["start"],
        "end": scene["end"],
        "transcription": phrase,
        "phonetic_transcription": phonetic,
    }


# =========================
# Spatial audio
# =========================

def get_hrir_pair(scene: dict, rir: sofar.Sofa, hrir_data: dict) -> tuple:
    """
    Retrieve a pair of Head-Related Impulse Responses (HRIR) indices corresponding to a given scene
    configuration and Room Impulse Response (RIR) data.

    This function determines two indices within the RIR SourcePosition dataset based on specified
    head direction and loudspeaker positions. The calculated indices are then used to reference
    HRIR data for a specific scene setup.

    :param scene: Dictionary containing scene configuration. Must include 'rir' which specifies
        'head_direction' as the direction of the listener's head in degrees, and 'loudspeakers',
        which is an array defining the positions of the loudspeakers for the scene.
    :param rir: Room Impulse Response (RIR) object that contains information about the
        sound source positions. The attribute 'SourcePosition' within this object is a
        numpy array consisting of position data.
    :param hrir_data: Dictionary containing HRIR data. Must include 'angles', which defines the head
        angles for HRIR calculations. These angles are used to obtain the second HRIR pair index.

    :return: A tuple containing three indices:
        - The first index corresponds to the positions in `rir.SourcePosition` where the y-coordinate
          is zero (horizontal plane alignment).
        - The second index corresponds to the HRIR at the given head direction angle.
        - The third index corresponds to the HRIR at the calculated angle derived from the
          loudspeaker positions and head direction.

    :rtype: tuple
    """
    rir_idx = np.where(np.isclose(rir.SourcePosition[:, 1], 0))[0]
    positions = rir.SourcePosition[rir_idx]

    angle1 = scene['rir']['head_direction']
    speakers = scene['rir']['loudspeakers']

    idx1 = np.where(np.all(np.isclose(positions, [angle1, 0, 1.5]), axis=1))[0][0]

    angle2 = (
        get_angle(hrir_data['angles'], speakers[0], speakers[1]) + angle1
    ) % 360

    idx2 = np.where(np.all(np.isclose(positions, [angle2, 0, 1.5]), axis=1))[0][0]

    return rir_idx, idx1, idx2


def spatialize(
        mixture: np.ndarray,
        mix_sr: int,
        scene: dict,
        rir:sofar.Sofa,
        hrir_data: dict,
        cfg: DictConfig
)-> np.ndarray:
    """
    Spatializes an input audio mixture using provided spatial audio scene configuration, room impulse
    response (RIR), head-related impulse response (HRIR) data, and a system configuration.

    This function applies spatial audio processing steps to model sound propagation and binaural
    reproduction, creating a spatially localized or immersive audio output. The process includes
    convolving the audio mixture with room and head-related impulse responses and summing the results
    across channels for binaural playback.

    :param mixture: A 2D NumPy array representing the input audio mixture. Expected shape is
        (samples, channels).
    :param mix_sr: Sampling rate of the input mixture audio in Hz.
    :param scene: Dictionary containing information about the spatial audio scene. It must define
        properties such as loudspeaker positions and HOA (higher-order ambisonics) configuration.
    :param rir: SOFA (Spatially Oriented Format for Acoustics) object containing the room impulse
        response data.
    :param hrir_data: Dictionary containing head-related impulse response data, including matrix
        metadata corresponding to the HRIR filters.
    :param cfg: System configuration object of type `DictConfig`. This object includes file paths
        or other configuration settings related to processing.

    :return: A 2D NumPy array representing the spatialized binaural audio output.
    """
    rir_idx, i1, i2 = get_hrir_pair(scene, rir, hrir_data)

    rir_data = rir.Data_IR[rir_idx]
    rir_sr = rir.Data_SamplingRate

    rir_signal = np.array([
        ensure_sr(rir_data[i1], rir_sr, mix_sr),
        ensure_sr(rir_data[i2], rir_sr, mix_sr),
    ])

    hrir_meta = {"matrix": np.asarray(hrir_data["matrix"])[[i1, i2]]}

    out = []

    for ch, spk in enumerate(scene["rir"]["loudspeakers"]):
        hoa_path = Path(cfg.path.hoa) / f"{scene['hoa']['hoa']}_{spk}_sh_rirs.wav"
        hoa_signal, hoa_sr = sf.read(hoa_path)

        hoa_signal = ensure_sr(hoa_signal, hoa_sr, mix_sr)

        hoa = ambisonic_convolve(mixture[:, ch], hoa_signal, order=4)
        out.append(binaural_mixdown(hoa, rir_signal, hrir_meta))

    result = np.sum(out, axis=0)

    del out, hoa, hoa_signal, rir_signal
    return result

# =========================
# Binaural mixdown
# =========================
def binaural_mixdown(
    ambisonic_signals: np.ndarray,
    hrir_data: np.ndarray,
    hrir_metadata: dict,
) -> np.ndarray:
    """
    Performs binaural mixdown of ambisonic signals using head-related impulse response (HRIR) data.

    This function takes ambisonic signals, corresponding HRIR data, and HRIR metadata to produce
    stereo audio signals. The operation involves decoding the ambisonic signals based on the input
    matrix from the metadata, applying the HRIR data to each decoded channel, and outputting the
    stereo convolved audio.

    :param ambisonic_signals: Input ambisonic signals represented as a 2D numpy array
        where rows correspond to time samples and columns correspond to ambisonic channels.
    :param hrir_data: HRIR data in a 3D numpy array format where dimensions represent
        time samples, positions, and stereo channels respectively.
    :param hrir_metadata: A dictionary containing metadata about the HRIR, including a
        "matrix" key for decoding the ambisonic input signals.
    :return: A 2D numpy array of stereo audio signals with rows as time samples and
        two columns representing left and right channels.
    """

    matrix = np.array(hrir_metadata["matrix"])
    # print(f"Decoding signal with shape {ambisonic_signals.shape}")
    # print(f"Decoding to {matrix.shape[0]} positions")

    n_chans = ambisonic_signals.shape[1]
    inv_matrix = np.linalg.pinv(matrix[:, 0:n_chans])
    y = np.dot(ambisonic_signals, inv_matrix)

    hrir_data = np.reshape(hrir_data, (hrir_data.shape[2], hrir_data.shape[0], hrir_data.shape[1]))
    stereo_audio = np.zeros([y.shape[0] + hrir_data.shape[0] - 1, 2])
    for i in np.arange(y.shape[1]):
        stereo_audio[:, 0] += convolve(y[:, i], hrir_data[:, i, 0])
        stereo_audio[:, 1] += convolve(y[:, i], hrir_data[:, i, 1])

    return stereo_audio


# =========================
# Hearing loss
# =========================

def apply_hearing_loss(audio, scene, ear, cfg):
    if not scene["audiogram"]:
        return audio, {}

    meta = scene["audiogram"].copy()

    if cfg.only_metadata:
        audio = None
    else:
        aud = Audiogram(
            levels=scene["audiogram"]["levels"],
            frequencies=scene["audiogram"]["frequencies"],
        )

        ear.set_audiogram(aud)

        audio = normalize_to_target_spl(
            audio,
            target_spl=cfg.audio.target_spl,
            reference_spl=cfg.audio.reference_spl_hl,
        )

        left = ear.process(audio[:, 0])[0]
        right = ear.process(audio[:, 1])[0]

        audio = np.stack((left, right), axis=1)

    return audio, meta


# =========================
# Postprocess
# =========================

def postprocess(audio, cfg):
    audio = normalize_to_target_spl(
        audio,
        target_spl=cfg.audio.target_spl,
        reference_spl=cfg.audio.reference_spl_output,
    )

    return apply_fade(
        audio,
        sr=cfg.audio.sample_rate,
        fade_in_ms=cfg.audio.fade_in_duration,
        fade_out_ms=cfg.audio.fade_out_duration,
    )


# =========================
# Main processing
# =========================

def trim_tail(audio, threshold_db=-60, original_length: int = 0) -> np.ndarray:
    """
    Trims silence or noise from the tail of an audio signal based on a specified
    decibel threshold. If no part of the audio exceeds the threshold, the original
    audio array is returned.

    This function processes multichannel audio and evaluates energy levels
    averaged over all channels to identify trailing regions below the threshold
    and remove them.

    :param audio: Array representing the audio signal. It is expected to be a
        2-dimensional NumPy array where rows correspond to audio samples and
        columns correspond to channels.
    :type audio: np.ndarray
    :param threshold_db: Decibel threshold for detecting significant audio
        levels. The default is set to -60 dB.
    :type threshold_db: float
    :param original_length: Minimum number of samples to retain regardless
        of dynamic trimming. Ensures a constant output size if required.
    :return: Truncated audio array with trailing segments below the specified
        threshold removed. If the entire audio signal is below the threshold,
        the input audio will be returned unchanged.
    :rtype: np.ndarray
    """


    # Convert to mono energy for detection
    energy = np.mean(audio**2, axis=1)

    # Avoid log(0)
    energy_db = 10 * np.log10(energy + 1e-12)

    # Find last index above threshold
    valid = np.where(energy_db > threshold_db)[0]

    if len(valid) == 0:
        return audio

    last_idx = max(valid[-1], original_length)
    return audio[:last_idx + 1]


def add_background_noise(audio, scene, cfg):
    # if scene['noise']['noise_file'] =='file166_043200000_loc17_day1':
    #     print(scene['noise']['noise_file'])
    noise_path = Path(cfg.path.noise) / f"{scene['noise']['noise_file']}"
    noise, noise_sr = sf.read(noise_path)
    noise = noise.astype(np.float32)

    noise = ensure_sr(noise, noise_sr, cfg.audio.sample_rate)
    noise_segment = noise[
        int(scene['noise']['start'] * cfg.audio.sample_rate) :
        audio.shape[0] + int(scene['noise']['start'] * cfg.audio.sample_rate)
    ]
    if len(noise_segment) < len(audio):
        pad_amount = len(audio) - len(noise_segment)

        if int(scene['noise']['start'] * cfg.audio.sample_rate) - pad_amount > 0:
            noise_segment = noise[
                int(scene['noise']['start'] * cfg.audio.sample_rate - pad_amount) :
                audio.shape[0] + int(scene['noise']['start'] * cfg.audio.sample_rate)
            ]
        else:
            noise_segment = np.pad(noise_segment, ((0, pad_amount), (0, 0)))

    signal_rms = np.sqrt(np.mean(audio ** 2))
    noise_rms = np.sqrt(np.mean(noise_segment ** 2))

    scale = signal_rms / (10 ** (scene['noise']['snr'] / 20) * noise_rms)
    noise_segment = noise_segment * scale

    return audio + noise_segment


def process_group(group, output_path, hrir_data, cfg, dictionary, ear):
    with open(group, "r") as f:
        scenes = json.load(f)

    meta_group: list = []
    group_peak: float = 0.0
    peak_track: str = ""

    for scene in tqdm(
            scenes,
            desc="Scenes",
            position=1,
            leave=False,
            dynamic_ncols=True
    ):

        metadata = build_metadata(scene, dictionary)

        if cfg.only_metadata:
            audio = None
        else:
            mix_path = Path(cfg.path.tracks_path) / scene['filepath'] / f"{scene['filepath']}.flac"
            if not mix_path.exists():
                continue

            mixture, mix_sr = load_excerpt(mix_path, scene["start"], scene["end"])

            rir = sofar.read_sofa(
                Path(cfg.path.rir)
                / scene['rir']['rir_file']
                / 'HRTF/HRTF/48kHz'
                / f"{scene['rir']['rir_file']}_FreeFieldCompMinPhase_48kHz.sofa",
                verbose=False
            )

            audio = spatialize(mixture, mix_sr, scene, rir, hrir_data, cfg)
            del rir

            audio = trim_tail(audio, threshold_db=-45, original_length=mixture.shape[0])#eps=1e-2)

            audio /= np.max(np.abs(audio))

            audio = add_background_noise(audio, scene, cfg)

        metadata.update({
            'snr': scene['noise']['snr'],
            'noise_file': scene['noise']['noise_file'],
            'hrir': scene['rir']['rir_file'],
            'loudspeaker_positions': scene['rir']['loudspeakers'],
            'head_direction': scene['rir']['head_direction'],
            'hoa': scene['hoa']['hoa'],
        })
        audio, hl_meta = apply_hearing_loss(audio, scene, ear, cfg)
        metadata.update(hl_meta)


        meta_group.append(metadata)
        if cfg.only_metadata:
            peak_track = 0.0
            group_peak = 0.0
        else:
            audio = postprocess(audio, cfg)

            peak = np.max(np.abs(audio))
            if peak > group_peak:
                group_peak = peak
                peak_track = f"{scene['group_id']}/{scene['track_id']}"

            out_path = output_path / cfg.path.wav_dir / scene['group_id'] / f"{scene['track_id']}.wav"
            out_path.parent.mkdir(parents=True, exist_ok=True)

            sf.write(out_path, audio, cfg.audio.sample_rate, subtype='FLOAT')
            del mixture, audio
            del hl_meta

            gc.collect()

    meta_file = output_path / cfg.path.metadata_path / f"{group.stem}.json"
    meta_file.parent.mkdir(parents=True, exist_ok=True)

    with open(meta_file, "w") as f:
        json.dump(meta_group, f, indent=2)

    return {"peak": group_peak, "track": peak_track}


# =========================
# Entry point
# =========================

@hydra.main(version_base="1.3", config_name="generate_audio_segment", config_path="conf")
def main(cfg: DictConfig):

    output_path = Path(cfg.path.output_dir)

    dictionary = load_beep_dict(cfg.path.beep_path)

    with open(cfg.path.hrir_data, "r") as f:
        hrir_data = json.load(f)

    groups = sorted([x for x in (output_path / cfg.path.groups_path).glob("*.json") if x.stem[0] != '.'])

    ear = Ear(equiv_0db_spl=100, sample_rate=cfg.audio.sample_rate, ahr=20)

    peak_value = 0
    peak_track = ""

    group_start = 0
    group_end = -1
    if cfg.subset.run_subset:
        group_start = cfg.subset.group_start - 1
        group_end = cfg.subset.group_end

    for group in tqdm(groups[group_start:group_end], desc="Groups", position=0):
        res = process_group(group, output_path, hrir_data, cfg, dictionary, ear)

        if res["peak"] > peak_value:
            peak_value = res["peak"]
            peak_track = res["track"]

    print(f"Max peak: {peak_value:.6f}")
    print(f"Peak track: {peak_track}")


if __name__ == "__main__":
    main()