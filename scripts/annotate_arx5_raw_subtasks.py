#!/usr/bin/env python3
"""
为 ARX5 原始轨迹添加 subtask 分段标注。

核心规则：
- 每个 episode 写入 `subtask_annotations.json`。
- 以 task 维度复用 subtask 模板：
  - 该 task 首条轨迹：输入 subtask 名称和各段 end_frame。
  - 同 task 后续轨迹：只输入各段 end_frame。
- start_frame 自动由上一段推导。
- 最后一段 end_frame 自动补到末帧。
- 可在每个 episode 开始前自动打开 `images/base` 目录辅助查看。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

EPISODE_PATTERN = re.compile(r"^episode_(\d+)$")
ENGLISH_SUBTASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]*$")

# 内置 subtask 模板：标注当前数据集（双臂咖啡机制作咖啡任务）时直接复用，
# 无需逐条输入子任务名称，每个 episode 只需逐段标注结束帧。
# 设为空列表 [] 可回退到原有交互式流程（首条轨迹输入名称 + 同 task 后续轨迹复用）。
# 命名须符合 ENGLISH_SUBTASK_PATTERN：仅允许字母/数字/空格/下划线/连字符，不能有标点。
BUILTIN_SUBTASK_TEMPLATE: list[str] = [
    "Pick up the portafilter and place it under the coffee grinder",
    "Fill the portafilter with ground coffee",#拿到压粉器算在这里
    "Tamp the coffee grounds", #放下咖啡松开夹子抬手算在这里
    "Lock the portafilter onto the machine",#压粉器归位算在这里
    "Pour milk into the cup",
    "Brew coffee",#放回牛奶杯算在这里
    "Place the cup on the coaster",#松开夹子抬手算在这里
    "Detach and rinse the portafilter then return it",
]


@dataclass(frozen=True)
class Segment:
    subtask_name: str
    start_frame: int
    end_frame: int


def _parse_episode_selector(selector: str | None) -> set[int] | None:
    if selector is None or selector.strip() == "":
        return None

    selected: set[int] = set()
    chunks = [chunk.strip() for chunk in selector.split(",") if chunk.strip()]
    for chunk in chunks:
        if "-" in chunk:
            left, right = chunk.split("-", 1)
            start = int(left)
            end = int(right)
            if end < start:
                raise ValueError(f"区间 '{chunk}' 非法：结束值小于起始值。")
            selected.update(range(start, end + 1))
        else:
            selected.add(int(chunk))
    return selected


def _collect_episode_dirs(raw_root: Path, selected_indices: set[int] | None) -> list[tuple[Path, int]]:
    episodes: list[tuple[Path, int]] = []
    for path in raw_root.iterdir():
        if not path.is_dir():
            continue
        match = EPISODE_PATTERN.match(path.name)
        if match is None:
            continue
        episode_index = int(match.group(1))
        if selected_indices is not None and episode_index not in selected_indices:
            continue
        episodes.append((path, episode_index))
    episodes.sort(key=lambda item: item[1])
    return episodes


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        temp_path = Path(tmp.name)
    os.replace(temp_path, path)


def _read_json_or_default(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} 的 JSON 格式无效: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} 应为 JSON 对象，实际为 {type(payload).__name__}。")
    return payload


def _resolve_num_frames(episode_dir: Path, strict: bool) -> int:
    meta_path = episode_dir / "meta.json"
    obs_path = episode_dir / "observation_state.npy"
    if not obs_path.exists():
        raise FileNotFoundError(f"缺少观测数组文件: {obs_path}")

    obs_shape = np.load(obs_path, mmap_mode="r").shape
    if len(obs_shape) == 0:
        raise ValueError(f"{obs_path} 的数组形状无效: {obs_shape}")
    obs_frames = int(obs_shape[0])

    meta_frames: int | None = None
    if meta_path.exists():
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(meta_obj, dict) and "num_frames" in meta_obj:
            try:
                meta_frames = int(meta_obj["num_frames"])
            except (TypeError, ValueError):
                meta_frames = None

    if meta_frames is not None and meta_frames != obs_frames:
        message = (
            f"[警告] {episode_dir.name}: meta.json 中 num_frames={meta_frames} "
            f"与 observation_state.npy 帧数={obs_frames} 不一致；将使用 observation_state.npy 的长度。"
        )
        if strict:
            raise ValueError(message)
        print(message)

    return obs_frames


def _read_episode_task(episode_dir: Path, strict: bool) -> str:
    meta_path = episode_dir / "meta.json"
    if not meta_path.exists():
        if strict:
            raise FileNotFoundError(f"缺少 {meta_path}")
        print(f"[警告] {episode_dir.name}: 缺少 meta.json，使用兜底 task='unknown_task'")
        return "unknown_task"

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        if strict:
            raise ValueError(f"{episode_dir} 的 meta.json 无效: {exc}") from exc
        print(f"[警告] {episode_dir.name}: meta.json 无效，使用兜底 task='unknown_task'")
        return "unknown_task"

    task = meta.get("task") if isinstance(meta, dict) else None
    if not isinstance(task, str) or task.strip() == "":
        if strict:
            raise ValueError(f"{episode_dir.name}: meta.json 缺少非空 'task' 字段。")
        print(f"[警告] {episode_dir.name}: meta.json 的 task 为空，使用兜底 task='unknown_task'")
        return "unknown_task"
    return task.strip()


def _extract_subtask_template_from_annotation(
    annotation_path: Path, *, strict: bool
) -> list[str] | None:
    if not annotation_path.exists():
        return None

    try:
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        if strict:
            raise ValueError(f"{annotation_path} 的 JSON 格式无效: {exc}") from exc
        print(f"[警告] {annotation_path} 格式无效，忽略上一条标注复用。")
        return None

    if not isinstance(payload, dict):
        if strict:
            raise ValueError(f"{annotation_path} 应为 JSON 对象。")
        print(f"[警告] {annotation_path} 结构异常，忽略上一条标注复用。")
        return None

    segments = payload.get("segments")
    if not isinstance(segments, list):
        if strict:
            raise ValueError(f"{annotation_path} 缺少有效的 'segments' 列表。")
        print(f"[警告] {annotation_path} 缺少有效 segments，忽略上一条标注复用。")
        return None

    template: list[str] = []
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict):
            if strict:
                raise ValueError(f"{annotation_path} 的第 {i} 个 segment 不是对象。")
            print(f"[警告] {annotation_path} 的 segment 结构异常，忽略上一条标注复用。")
            return None
        name = seg.get("subtask_name")
        if not isinstance(name, str) or not name.strip():
            if strict:
                raise ValueError(f"{annotation_path} 的第 {i} 个 segment 缺少非空 subtask_name。")
            print(f"[警告] {annotation_path} 含空 subtask_name，忽略上一条标注复用。")
            return None
        template.append(name.strip())

    if len(template) == 0:
        if strict:
            raise ValueError(f"{annotation_path} 的 segments 为空，无法复用。")
        print(f"[警告] {annotation_path} 未包含可复用的子任务名称，忽略上一条标注复用。")
        return None
    return template


def _load_prev_episode_subtask_template(
    *,
    raw_root: Path,
    current_episode_index: int,
    current_task: str,
    strict: bool,
) -> list[str] | None:
    if current_episode_index <= 0:
        return None

    prev_episode_dir = raw_root / f"episode_{current_episode_index - 1:06d}"
    if not prev_episode_dir.is_dir():
        return None

    prev_task = _read_episode_task(prev_episode_dir, strict=strict)
    if prev_task != current_task:
        return None

    annotation_path = prev_episode_dir / "subtask_annotations.json"
    template = _extract_subtask_template_from_annotation(annotation_path, strict=strict)
    if template is None:
        return None
    return template


def _format_template_lines(template: list[str]) -> str:
    return "\n".join(f"  子任务{i}: {name};" for i, name in enumerate(template, start=1))


def _open_base_images_folder(episode_dir: Path) -> None:
    base_dir = episode_dir / "images" / "base"
    first_frame = base_dir / "frame_000000.png"
    if not base_dir.is_dir():
        print(f"[警告] {episode_dir.name}: 缺少 images/base，跳过自动打开。")
        return

    nautilus = shutil.which("nautilus")
    if nautilus is not None:
        # `--select` is supported by Nautilus and helps focus the first frame.
        if first_frame.exists():
            proc = subprocess.Popen([nautilus, "--select", str(first_frame)])
            if proc.poll() is None:
                return
        proc = subprocess.Popen([nautilus, str(base_dir)])
        if proc.poll() is None:
            return

    xdg_open = shutil.which("xdg-open")
    if xdg_open is not None:
        subprocess.Popen([xdg_open, str(base_dir)])
        return

    print("[警告] 未找到 `nautilus` 或 `xdg-open`，跳过自动打开。")


def _is_valid_english_subtask_name(name: str) -> bool:
    return ENGLISH_SUBTASK_PATTERN.fullmatch(name) is not None


def _prompt_non_empty(
    prompt: str,
    default: str | None = None,
    *,
    english_only: bool = False,
    allow_back: bool = False,
) -> str:
    while True:
        raw = input(prompt).strip()
        if allow_back and raw.lower() == "back":
            return "back"
        if raw:
            if english_only and not _is_valid_english_subtask_name(raw):
                print("  [错误] 子任务名称需为英文：仅允许字母/数字/空格/下划线/连字符。")
                continue
            return raw
        if default is not None:
            if english_only and not _is_valid_english_subtask_name(default):
                print("  [错误] 默认子任务名称不符合英文命名规则，请手动输入英文名称。")
                continue
            return default
        print("  [错误] 输入不能为空。")


def _prompt_end_frame(start_frame: int, max_allowed: int, context: str) -> int | str:
    while True:
        raw = input(
            f"  请输入 {context} 的结束帧序号（范围 {start_frame}~{max_allowed}，"
            "输入 'finish' 自动补齐末段，输入 'back' 回退上一段）: "
        ).strip().lower()
        if raw == "finish":
            return "finish"
        if raw == "back":
            return "back"
        try:
            value = int(raw)
        except ValueError:
            print("  [错误] 请输入整数帧号，或输入 'finish' / 'back'。")
            continue
        if value < start_frame or value > max_allowed:
            print(f"  [错误] 超出范围：{value}，应在 [{start_frame}, {max_allowed}] 之间。")
            continue
        return value


def _build_segments_for_new_task(task: str, num_frames: int) -> tuple[list[Segment], list[str]]:
    print(f"[模板] 检测到新 task: '{task}'")
    print("  需要先创建该 task 的子任务模板：逐段输入子任务名称（英文）和结束帧序号。")
    print("  可用命令：'finish' 自动补齐最后一段，'back' 回退上一段（可连续回退）。")
    print("  注意：在子任务名称和结束帧序号输入阶段都可使用 'back'。")

    segments: list[Segment] = []
    template: list[str] = []
    while True:
        cursor = segments[-1].end_frame + 1 if segments else 0
        if cursor >= num_frames:
            break

        subtask_order = len(segments) + 1
        default_name = segments[-1].subtask_name if segments else None
        if default_name is None:
            subtask = _prompt_non_empty(
                f"  请输入子任务{subtask_order}（英文，可输入 'back' 回退）: ",
                english_only=True,
                allow_back=True,
            )
        else:
            subtask = _prompt_non_empty(
                f"  请输入子任务{subtask_order}（英文，回车复用 '{default_name}'，或输入 'back' 回退）: ",
                default=default_name,
                english_only=True,
                allow_back=True,
            )
        if subtask == "back":
            if not segments:
                print("  [提示] 当前已在起点，没有可回退的分段。")
                continue
            removed_seg = segments.pop()
            removed_name = template.pop()
            print(
                f"  [回退] 已撤销分段 '{removed_name}' "
                f"{removed_seg.start_frame}->{removed_seg.end_frame}"
            )
            continue

        max_allowed = num_frames - 1
        end_raw = _prompt_end_frame(cursor, max_allowed, f"子任务 '{subtask}'")
        if end_raw == "back":
            if not segments:
                print("  [提示] 当前已在起点，没有可回退的分段。")
                continue
            removed_seg = segments.pop()
            removed_name = template.pop()
            print(
                f"  [回退] 已撤销分段 '{removed_name}' "
                f"{removed_seg.start_frame}->{removed_seg.end_frame}"
            )
            continue

        if end_raw == "finish":
            end_frame = num_frames - 1
        else:
            end_frame = int(end_raw)

        segments.append(Segment(subtask_name=subtask, start_frame=cursor, end_frame=end_frame))
        template.append(subtask)

        if end_raw == "finish":
            print(f"  [自动] 当前分段 '{subtask}' 结束帧自动补齐为 {end_frame}")
            break

    return segments, template


def _build_segments_with_template(task: str, template: list[str], num_frames: int) -> list[Segment]:
    if len(template) == 0:
        raise ValueError(f"task '{task}' 的模板为空。")
    if len(template) > num_frames:
        raise ValueError(
            f"task '{task}' 的模板段数为 {len(template)}，但该 episode 仅有 {num_frames} 帧。"
        )

    print(f"[模板] 复用 task '{task}' 的模板：")
    print(_format_template_lines(template))
    print("  可用命令：'finish' 自动补齐最后一段，'back' 回退上一段（可连续回退）。")

    segments: list[Segment] = []
    index = 0
    while index < len(template):
        cursor = segments[-1].end_frame + 1 if segments else 0
        subtask = template[index]
        subtask_order = index + 1
        remaining_segments = len(template) - index - 1
        if remaining_segments == 0:
            end_frame = num_frames - 1
            segments.append(Segment(subtask_name=subtask, start_frame=cursor, end_frame=end_frame))
            print(f"  [自动] 最后一段 '{subtask}' 的结束帧序号自动设为 {end_frame}")
            break

        max_allowed = num_frames - 1 - remaining_segments
        end_raw = _prompt_end_frame(cursor, max_allowed, f"子任务{subtask_order} '{subtask}'")
        if end_raw == "back":
            if not segments:
                print("  [提示] 当前已在起点，没有可回退的分段。")
                continue
            removed_seg = segments.pop()
            print(
                f"  [回退] 已撤销分段 '{removed_seg.subtask_name}' "
                f"{removed_seg.start_frame}->{removed_seg.end_frame}"
            )
            index -= 1
            continue
        if end_raw == "finish":
            end_frame = num_frames - 1
            segments.append(Segment(subtask_name=subtask, start_frame=cursor, end_frame=end_frame))
            print(f"  [自动] 当前分段 '{subtask}' 结束帧自动补齐为 {end_frame}")
            break

        end_frame = int(end_raw)
        segments.append(Segment(subtask_name=subtask, start_frame=cursor, end_frame=end_frame))
        index += 1

    return segments


def _validate_segments(segments: list[Segment], num_frames: int) -> None:
    if not segments:
        raise ValueError("未生成任何分段。")
    if segments[0].start_frame != 0:
        raise ValueError(f"第一段必须从 0 开始，当前为 {segments[0].start_frame}。")
    if segments[-1].end_frame != num_frames - 1:
        raise ValueError(
            f"最后一段必须结束于 {num_frames - 1}，当前为 {segments[-1].end_frame}。"
        )

    prev_end = -1
    for i, seg in enumerate(segments):
        if not seg.subtask_name.strip():
            raise ValueError(f"第 {i} 段的 subtask_name 为空。")
        if seg.start_frame != prev_end + 1:
            raise ValueError(
                f"第 {i} 段 start_frame={seg.start_frame} 与上一段 end={prev_end} 不连续。"
            )
        if seg.end_frame < seg.start_frame:
            raise ValueError(
                f"第 {i} 段 end_frame={seg.end_frame} 小于 start_frame={seg.start_frame}。"
            )
        if seg.end_frame >= num_frames:
            raise ValueError(
                f"第 {i} 段 end_frame={seg.end_frame} 超出范围（num_frames={num_frames}）。"
            )
        prev_end = seg.end_frame


def _build_annotation_payload(
    episode_name: str,
    task: str,
    num_frames: int,
    segments: list[Segment],
    annotator: str | None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    payload: dict[str, Any] = {
        "version": 1,
        "episode_name": episode_name,
        "task": task,
        "num_frames": num_frames,
        "segments": [
            {
                "subtask_name": seg.subtask_name,
                "start_frame": seg.start_frame,
                "end_frame": seg.end_frame,
            }
            for seg in segments
        ],
        "updated_at": now,
    }
    if annotator:
        payload["annotator"] = annotator
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "为 ARX5 原始轨迹进行 subtask 分段标注。"
            "每个 task 的首条轨迹用于建立模板，后续轨迹复用模板。"
        )
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("~/workspace/datasets/arx5/raw_socks600_v2_cap").expanduser(),
        help="原始数据集根目录（包含 episode_*）。",
    )
    parser.add_argument(
        "--episodes",
        type=str,
        default=None,
        help="可选：指定子集，如 '0,3,5-9'。",
    )
    parser.add_argument(
        "--start-episode",
        type=int,
        default=None,
        help="可选：从该 episode 序号开始标注（含该序号）。",
    )
    parser.add_argument(
        "--end-episode",
        type=int,
        default=None,
        help="可选：标注到该 episode 序号结束（含该序号）。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若已存在 subtask_annotations.json，则覆盖重写。",
    )
    parser.add_argument(
        "--annotator",
        type=str,
        default=None,
        help="可选：标注人名称，写入每个标注文件。",
    )
    parser.add_argument(
        "--template-file",
        type=Path,
        default=None,
        help="task 模板文件路径（默认 <raw_root>/subtask_templates.json）。",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="严格模式：元数据不一致时直接报错退出。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="演练模式：不写入任何文件。",
    )
    parser.add_argument(
        "--open-base-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="每个 episode 开始前自动打开 <episode>/images/base。",
    )
    args = parser.parse_args()

    if BUILTIN_SUBTASK_TEMPLATE:
        invalid = [s for s in BUILTIN_SUBTASK_TEMPLATE if not _is_valid_english_subtask_name(s)]
        if invalid:
            raise SystemExit(
                f"[错误] BUILTIN_SUBTASK_TEMPLATE 含非法名称"
                f"（仅允许字母/数字/空格/下划线/连字符）: {invalid}"
            )

    raw_root = args.raw_root.expanduser().resolve()
    if not raw_root.is_dir():
        raise SystemExit(f"[错误] raw_root 不是有效目录: {raw_root}")

    selected_indices = _parse_episode_selector(args.episodes)
    episodes = _collect_episode_dirs(raw_root, selected_indices)
    if args.start_episode is not None:
        episodes = [item for item in episodes if item[1] >= args.start_episode]
    if args.end_episode is not None:
        episodes = [item for item in episodes if item[1] <= args.end_episode]
    if (
        args.start_episode is not None
        and args.end_episode is not None
        and args.end_episode < args.start_episode
    ):
        raise ValueError("--end-episode 不能小于 --start-episode。")
    if not episodes:
        print("[警告] 未找到匹配的 episode_* 目录。")
        return

    template_file = (
        args.template_file.expanduser().resolve()
        if args.template_file is not None
        else (raw_root / "subtask_templates.json").resolve()
    )
    template_blob = _read_json_or_default(template_file, default={"version": 1, "templates": {}})
    templates = template_blob.get("templates", {})
    if not isinstance(templates, dict):
        raise ValueError(f"模板文件结构无效: {template_file}，'templates' 必须是对象。")

    processed = 0
    skipped = 0
    template_changed = False

    print(f"[信息] 数据根目录: {raw_root}")
    print(f"[信息] 待处理 episode 数量: {len(episodes)}")
    print(f"[信息] 模板文件: {template_file}")
    if args.dry_run:
        print("[信息] 当前为 dry-run 模式：不会写入任何文件。")

    for episode_dir, episode_index in episodes:
        annotation_path = episode_dir / "subtask_annotations.json"
        if annotation_path.exists() and not args.overwrite:
            print(f"[跳过] {episode_dir.name}: 标注文件已存在（可使用 --overwrite 覆盖）。")
            skipped += 1
            continue

        print("\n" + "=" * 72)
        print(f"[轨迹] {episode_dir.name} (index={episode_index})")
        print("[提示] 输入结束帧序号时可使用：'back' 回退上一段，'finish' 自动补齐到末帧。")
        if args.open_base_images:
            _open_base_images_folder(episode_dir)

        task = _read_episode_task(episode_dir, strict=args.strict)
        num_frames = _resolve_num_frames(episode_dir, strict=args.strict)
        print(f"[信息] task='{task}', 帧数={num_frames}")

        if BUILTIN_SUBTASK_TEMPLATE:
            template_for_task = BUILTIN_SUBTASK_TEMPLATE
            print("[模板] 使用脚本内置 subtask 模板（仅需逐段标注结束帧）：")
            print(_format_template_lines(BUILTIN_SUBTASK_TEMPLATE))
        else:
            prev_template = _load_prev_episode_subtask_template(
                raw_root=raw_root,
                current_episode_index=episode_index,
                current_task=task,
                strict=args.strict,
            )
            if prev_template is not None:
                template_for_task = prev_template
                templates[task] = prev_template
                template_changed = True
                print("[信息] 检测到上一条同 task 标注，已复用子任务名称模板：")
                print(_format_template_lines(prev_template))
            else:
                template_for_task = templates.get(task)
        segments: list[Segment]
        if isinstance(template_for_task, list) and all(isinstance(x, str) and x for x in template_for_task):
            segments = _build_segments_with_template(task, template_for_task, num_frames)
        elif template_for_task is None:
            segments, new_template = _build_segments_for_new_task(task, num_frames)
            templates[task] = new_template
            template_changed = True
            print(f"[信息] 已学习 task '{task}' 的模板: {new_template}")
        else:
            raise ValueError(
                f"task '{task}' 的模板无效：期望 list[str]，实际为 {type(template_for_task)}。"
            )

        _validate_segments(segments, num_frames)
        payload = _build_annotation_payload(
            episode_name=episode_dir.name,
            task=task,
            num_frames=num_frames,
            segments=segments,
            annotator=args.annotator,
        )

        unique_subtasks = list(dict.fromkeys(seg.subtask_name for seg in segments))
        print(
            f"[摘要] 分段数={len(segments)}, "
            f"subtask集合={unique_subtasks}, "
            f"覆盖范围=0->{num_frames - 1}"
        )

        if args.dry_run:
            print(f"[演练] 将写入: {annotation_path}")
        else:
            _atomic_write_json(annotation_path, payload)
            print(f"[完成] 已写入: {annotation_path}")
        processed += 1

    if template_changed:
        template_payload = {"version": 1, "templates": templates}
        if args.dry_run:
            print(f"[演练] 将写入模板文件: {template_file}")
        else:
            _atomic_write_json(template_file, template_payload)
            print(f"[完成] 已更新模板文件: {template_file}")

    print("\n" + "-" * 72)
    print(f"[最终] 已处理={processed}, 跳过={skipped}, 总数={len(episodes)}")


if __name__ == "__main__":
    main()

