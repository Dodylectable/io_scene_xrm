# ==========================================================================================
#   ANIMATION PARSER
#       Legacy of Kain: Soul Reaver, Soul Reaver 2 and Defiance segment animations (the
#       original games' data). Templates: DRM.bt / PCM.bt.
#
#       All three use one design: an animation is a set of KEYS spaced `time_per_key` apart
#       (time units are 1/3000 s, so 100 = one frame at 30 fps), and each model segment has
#       up to nine CHANNELS: rotation x y z (Euler angles, applied X first, then Y, then Z),
#       scale x y z, translation x y z (the segment's offset from its parent; without a
#       channel it stays at the segment's pivot).
#
#       WHERE THEY LIVE
#         Soul Reaver    inside the object .pcm, from the object's animation list. A record
#                        whose first dword is 0x0FACE0FF is a named placeholder.
#         Soul Reaver 2  each record is its own DRM block, reached through the object's
#                        list.
#         Defiance       DRM blocks of type 2 whose header id is the animation id; the
#                        object lists the ids it uses.
#         SR2 / Defiance section offsets are relative to the entry's own position.
#
#       SECTIONS: the game can play different animations on consecutive runs of segments
#       (e.g. upper and lower body); a record keeps one data block per section. The runs
#       aren't stored: a section ends where the next one's data begins.
#
#       UNITS
#         Soul Reaver     rotation 4096 per turn, scale 4096 = 1, translation in model
#                         units.
#         SR2 / Defiance  rotation in turns, scale 1 = 1, translation in model units.
#
#       The ROOT segment's translation is root motion (the game moves the object by its
#       change and keeps the segment at its pivot).
#
#       This module imports nothing from Blender.
# ==========================================================================================

import numpy as np

from ..io import Reader, ReadError, signed16

ANIM_ROTATION, ANIM_SCALE, ANIM_TRANSLATION = 1, 2, 4
ANIM_PLACEHOLDER = 0x0FACE0FF
ANIM_TIME_PER_FRAME = 100
"""Animation time units per frame at the games' 30 fps (3000 per second)."""
DEFIANCE_ANIMATION_BLOCK = 2
"""DRM block type of a Defiance animation."""

CHANNEL_SLOTS = 9
"""Per segment and key: rotation x y z (turns), scale x y z, translation x y z."""

SR1_STEP_INDEX = (-1, -2, -1, -1, 1, 2, 4, 7, -1, -2, -1, -1, 1, 2, 4, 7)
SR1_STEP_SIZE  = (7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 24, 26, 29, 32, 35, 38, 41, 45, 49, 53, 57, 62, 67, 72, 79, 85, 91, 97, 104,
                  111, 118, 126, 107, 115, 124, 133, 142, 152, 162, 173, 184, 196, 208, 221, 234, 248, 262, 277, 293, 309, 326, 343, 361, 380,
                  400, 421, 443, 466, 491, 518, 547, 579)
"""Soul Reaver's adaptive-delta tables, as the game ships them (entry 34 really is smaller than 33)."""

class AnimationMismatch(ValueError):
    """The record's channels don't line up with the model's segments: it was made for another skeleton (objects carry a few animations
    of the characters that use them)."""

def channel_slot(bit: int) -> int:
    """Mask bit (0-2 rotation, 4-6 scale, 8-10 translation) -> slot 0..8."""
    return bit - (bit >> 2)

def truncated_division(numerator: int, denominator: int) -> int:
    """Integer division rounding toward zero (the games' C division)."""
    quotient = abs(numerator) // abs(denominator)
    return quotient if (numerator >= 0) == (denominator > 0) else -quotient

# ------------------------------------------------------------------------------------------
# CHANNEL MASKS AND SECTIONS
# ------------------------------------------------------------------------------------------

def read_channel_masks(reader: Reader, offset: int, segment_count: int) -> list[int]:
    """Per segment, its channels as mask bits (0-2 rotation, 4-6 scale, 8-10 translation)."""
    kinds = reader.seek(offset).ubyte()
    run = (segment_count * 3 + 7) & ~7
    total_bits = 8 + run * bin(kinds & 7).count("1")
    stream = reader.seek(offset).read_bit_stream((total_bits + 7) // 8)
    masks, position = [0] * segment_count, 8
    for kind, shift in ((ANIM_ROTATION, 0), (ANIM_SCALE, 4), (ANIM_TRANSLATION, 8)):
        if not kinds & kind: continue
        for s in range(segment_count): masks[s] |= ((stream >> (position + 3 * s)) & 7) << shift
        position += run
    return masks

def read_channels(reader: Reader, masks: list[int], section_starts: list[int], key_count: int, read_channel) -> dict[tuple[int, int], list]:
    """Every channel in file order -> {(segment, slot): values per key}. `read_channel(reader, offset, key_count)` returns (values, size).
    Sections are consecutive segment runs: the next section starts when the read position reaches its data."""
    if not section_starts: return {}
    if any(b < a for a, b in zip(section_starts, section_starts[1:])): raise ValueError("animation sections out of order")
    channels, position, section = {}, section_starts[0], 0
    for segment, mask in enumerate(masks):
        while section + 1 < len(section_starts) and position == section_starts[section + 1]: section += 1
        for bit in range(11):
            if not mask >> bit & 1: continue
            values, size = read_channel(reader, position, key_count)
            channels[(segment, channel_slot(bit))] = values
            position += size
        if section + 1 < len(section_starts) and position > section_starts[section + 1]:
            raise AnimationMismatch(f"doesn't fit a {len(masks)}-segment model (section {section} runs into the next one at segment {segment})")
    return channels

# ------------------------------------------------------------------------------------------
# SOUL REAVER CHANNELS
# ------------------------------------------------------------------------------------------

def read_sr1_channel(reader: Reader, offset: int, key_count: int) -> tuple[list[int], int]:
    """One Soul Reaver channel -> (a signed 16-bit value per key, bytes used)."""
    head = reader.seek(offset).ushort()
    kind = head >> 13
    if kind in (0, 7):
        return list(reader.seek(offset).read(f"{key_count}h")), 2 * key_count
    if kind == 1:
        return [reader.seek(offset + 2).short()] * key_count, 4
    if kind == 2:
        index, value = head & 0xFF, reader.seek(offset + 2).ushort()
        words = reader.read(f"{(key_count + 3) >> 2}H")
        values = [signed16(value)]
        for key in range(1, key_count):
            code = (words[key >> 2] >> (4 * (key & 3))) & 0xF
            step = SR1_STEP_SIZE[index]
            delta = step + (step >> 3) if code & 4 else step >> 3
            if code & 2: delta += step >> 1
            if code & 1: delta += (step & 1) + (step >> 2)
            value = (value - delta if code & 8 else value + delta) & 0xFFFF
            index = min(63, max(0, index + SR1_STEP_INDEX[code]))
            values.append(signed16(value))
        return values, 4 + 2 * ((key_count + 3) >> 2)
    if kind == 3:
        count = head & 0xFFF
        words = reader.seek(offset + 2).read(f"{count}H")
        pieces = [(signed16(w << 5) >> 5, w >> 11) for w in words[1:]]
        values = []
        for key in range(key_count):
            value, remaining, piece = words[0], key, 0
            while piece < len(pieces) and pieces[piece][1] and remaining > pieces[piece][1]:
                value += pieces[piece][0]
                remaining -= pieces[piece][1]
                piece += 1
            if piece < len(pieces) and pieces[piece][1]: value += truncated_division(remaining * pieces[piece][0], pieces[piece][1])
            values.append(signed16(value))
        return values, 2 + 2 * count
    raise ValueError(f"unknown Soul Reaver channel kind {kind} at {offset:#x}")

def sr1_channel_units(channels: dict) -> dict:
    """Soul Reaver channel values -> turns (rotation, low 12 bits), scale factors and model units."""
    out = {}
    for (segment, slot), values in channels.items():
        if slot < 3: out[(segment, slot)] = [(v & 0xFFF) / 4096.0 for v in values]
        elif slot < 6: out[(segment, slot)] = [v / 4096.0 for v in values]
        else: out[(segment, slot)] = [float(v) for v in values]
    return out

# ------------------------------------------------------------------------------------------
# SOUL REAVER 2 / DEFIANCE CHANNELS
# ------------------------------------------------------------------------------------------

def read_float_channel(reader: Reader, offset: int, key_count: int) -> tuple[list[float], int]:
    """One Soul Reaver 2 / Defiance channel -> (a value per key, bytes used)."""
    kind, count = reader.seek(offset).vec2ss()
    if kind == 0:
        return list(reader.seek(offset + 4).read(f"{key_count}f")), 4 * (key_count + 1)
    if kind == 1:
        return [reader.seek(offset + 4).float32()] * key_count, 8
    if kind == 2:
        span_words = (count + 3) >> 2
        spans = reader.seek(offset + 4).read(f"{count}B")
        floats = reader.seek(offset + 4 + 4 * span_words).read(f"{count}f")
        start, rises, spans = floats[0], floats[1:], spans[1:]
        values = []
        for key in range(key_count):
            value, remaining, piece = start, key, 0
            while piece < len(rises) and spans[piece] and remaining > spans[piece]:
                value += rises[piece]
                remaining -= spans[piece]
                piece += 1
            if piece < len(rises) and spans[piece]: value += remaining * rises[piece] / spans[piece]
            values.append(value)
        return values, 4 * (1 + span_words + count)
    raise ValueError(f"unknown channel kind {kind} at {offset:#x}")

# ------------------------------------------------------------------------------------------
# RECORDS
# ------------------------------------------------------------------------------------------

def read_sr1_animation(reader: Reader, offset: int, segment_count: int) -> dict:
    """A Soul Reaver animation record (offset into the .pcm's data)."""
    if reader.seek(offset).uint32() == ANIM_PLACEHOLDER:
        return {"placeholder": reader.seek(offset + 6).read_null_terminated_string()}
    section_count, tail_time, _, _, key_count, time_per_key = reader.seek(offset).read("4BHh")
    section_starts = list(reader.seek(offset + 20).read(f"{section_count}I"))
    masks = read_channel_masks(reader, offset + 20 + 4 * section_count, segment_count)
    channels = sr1_channel_units(read_channels(reader, masks, section_starts, key_count, read_sr1_channel))
    return {"id": None, "key_count": key_count, "time_per_key": time_per_key, "tail_time": tail_time, "section_count": section_count,
            "segment_count": segment_count, "channels": channels}

def read_drm_animation(reader: Reader, offset: int, segment_count: int, defiance: bool) -> dict:
    """A Soul Reaver 2 / Defiance animation record (file offset of its block's data). Defiance records carry their segment count."""
    if not defiance and reader.seek(offset).uint32() == ANIM_PLACEHOLDER:
        return {"placeholder": reader.seek(offset + 6).read_null_terminated_string()}
    if defiance:
        anim_id, segment_count, section_count, tail_time, _, _, key_count, time_per_key = reader.seek(offset).read("HH4BHh")
        table = offset + 12
    else:
        _next, anim_id, section_count, tail_time, _, _, key_count, time_per_key = reader.seek(offset).read("Ii4BHh")
        table = offset + 16
    relative = reader.seek(table).read(f"{section_count}i")
    section_starts = [table + 4 * s + relative[s] for s in range(section_count)]
    masks = read_channel_masks(reader, table + 4 * section_count, segment_count)
    channels = read_channels(reader, masks, section_starts, key_count, read_float_channel)
    return {"id": anim_id, "key_count": key_count, "time_per_key": time_per_key, "tail_time": tail_time, "section_count": section_count,
            "segment_count": segment_count, "channels": channels}

def read_object_animations(obj, segment_count: int | None = None) -> list[dict]:
    """Every animation of a parsed original object (lok_pcm.SR1Object, lok_drm.SR2Object / DefianceObject), in list order, each with
    "index" and "label" added (failures come back with "error", plus "mismatch" when the record belongs to another skeleton). `segment_count` defaults to model 0's (Defiance records carry theirs)."""
    if segment_count is None: segment_count = len(obj.models[0]["segments"]) if obj.models else 0
    out = []
    def add(index: int, label: str, read) -> None:
        try: animation = read()
        except AnimationMismatch as error: animation = {"error": str(error), "mismatch": True}
        except (ValueError, IndexError, ReadError) as error: animation = {"error": str(error)}
        animation.update(index=index, label=label)
        out.append(animation)

    drm = getattr(obj, "drm", None)
    if drm is None: # Soul Reaver: offsets into the .pcm's data
        reader = Reader(obj.data)
        offsets = reader.seek(obj.anim_list).read(f"{obj.num_anims}I") if obj.anim_list and obj.num_anims > 0 else ()
        for i, offset in enumerate(offsets):
            if offset: add(i, f"{i}", lambda o=offset: read_sr1_animation(reader, o, segment_count))
    elif drm.pointer_size == 4: # Soul Reaver 2: packed pointers to blocks
        for i in range(obj.num_anims if obj.anim_list else 0):
            at = drm.pointer_at(obj.anim_list + 4 * i)
            if at is not None: add(i, f"{i}", lambda o=at: read_drm_animation(drm, o, segment_count, False))
    else: # Defiance: one block per animation, named by the block header's id
        seen = {}
        for b, header in enumerate(drm.headers):
            if header[1] & 0xFFFF != DEFIANCE_ANIMATION_BLOCK: continue
            anim_id = header[2]
            seen[anim_id] = seen.get(anim_id, 0) + 1
            label = f"{anim_id}" if seen[anim_id] == 1 else f"{anim_id}_{seen[anim_id]}"
            add(b, label, lambda o=drm.blocks[b][0]: read_drm_animation(drm, o, segment_count, True))
    return out

# ------------------------------------------------------------------------------------------
# POSES
# ------------------------------------------------------------------------------------------

def animation_key_values(animation: dict, pivots: list) -> np.ndarray:
    """(keys, segments, 9) array: rotation x y z in turns, scale, translation (relative to the parent), with the defaults filled in:
    no rotation, scale 1, translation = the segment's pivot."""
    keys, count = animation["key_count"], len(pivots)
    values = np.zeros((keys, count, CHANNEL_SLOTS), dtype=np.float64)
    values[:, :, 3:6] = 1.0
    values[:, :, 6:9] = np.asarray(pivots, dtype=np.float64).reshape(1, count, 3) if count else 0.0
    for (segment, slot), series in animation["channels"].items():
        if segment < count: values[:, segment, slot] = series
    return values
