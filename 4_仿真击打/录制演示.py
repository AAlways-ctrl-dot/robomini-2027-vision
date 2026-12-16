#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机甲杯 2027 · 任务④ 演示视频录制工具

合成三路信息录成一条 mp4：
    1. 第三人称机位  /media_cam/image   （仿真世界里的 media_cam，看整个机关 + 发射架）
    2. 枪口视角小窗  /camera/image_raw  （发射架相机，1280×720）
    3. 状态 HUD      /rune/state + /score + /rune/hit

用法（仿真已经在跑的前提下）：

    python3 录制演示.py --out /tmp/demo_task04.mp4

自动停止条件：进入 big 阶段并打完 5 个靶，再补 2 秒收尾；最长 --max-sec 秒。

注意：cv2.VideoWriter 不支持中文路径，所以先写 /tmp，再拷贝到「提交材料」。
"""

import argparse
import os
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage

from robomini_interfaces.msg import RuneHit, RuneState, ScoreBoard

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

OUT_W, OUT_H = 1280, 720
INSET_W, INSET_H = 400, 225

STAGE_NAME = {
    0: ("FIXED", "固定靶"),
    1: ("RANDOM_FIXED", "随机固定靶"),
    2: ("SMALL", "小能量机关"),
    3: ("BIG", "大能量机关"),
}

LIGHT_COLOR = {0: (110, 110, 110), 1: (0, 230, 90), 2: (255, 200, 0)}


def load_font(size, bold=False):
    for path in ((FONT_BOLD, FONT_PATH) if bold else (FONT_PATH,)):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size, index=0)
            except OSError:
                continue
    return ImageFont.load_default()


class Recorder(Node):
    def __init__(self, out_path, fps, max_sec, title_sec=1.8):
        super().__init__("task04_recorder")
        self.out_path = out_path
        self.fps = fps
        self.max_sec = max_sec

        self.frame_media = None
        self.frame_pov = None
        self.t_media = 0.0
        self.rune = None
        self.score = None
        self.hits = 0
        self.valid_hits = 0
        self.invalid_hits = 0
        self.hit_flash = 0.0
        self.hit_text = ""

        self.create_subscription(RosImage, "/media_cam/image", self.on_media, 5)
        self.create_subscription(RosImage, "/camera/image_raw", self.on_pov, 5)
        self.create_subscription(RuneState, "/rune/state", self.on_rune, 10)
        self.create_subscription(ScoreBoard, "/score", self.on_score, 10)
        self.create_subscription(RuneHit, "/rune/hit", self.on_hit, 20)

        self.writer = None
        self.t0 = None
        self.frames = 0
        self.done_at = None

        self.font_title = load_font(30, bold=True)
        self.font_big = load_font(34, bold=True)
        self.font_huge = load_font(58, bold=True)
        self.font = load_font(24)
        self.font_small = load_font(19)
        self.title_sec = title_sec

        self.get_logger().info("录制器就绪：等相机画面…（自动开始计时）")
        self.create_timer(1.0 / self.fps, self.tick)

    # ------------------------------------------------------------ 回调

    def on_media(self, msg):
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        arr = arr.reshape(msg.height, msg.width, -1)[:, :, :3]
        self.frame_media = arr
        self.t_media = time.time()

    def on_pov(self, msg):
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        self.frame_pov = arr.reshape(msg.height, msg.width, -1)[:, :, :3]

    def on_rune(self, msg):
        self.rune = msg

    def on_score(self, msg):
        self.score = msg

    def on_hit(self, msg):
        self.hits += 1
        if msg.valid:
            self.valid_hits += 1
            self.hit_text = "命中 +%d" % msg.score        # 只有有效命中才闪
            self.hit_flash = 1.0
        else:
            self.invalid_hits += 1                        # 无效命中只在面板里计数

    # ------------------------------------------------------------ 合成

    def draw_hud(self, img, elapsed):
        """PIL 画中文 HUD，返回 BGR。"""
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        d = ImageDraw.Draw(pil, "RGBA")

        # 顶部阶段进度条
        bar_x, bar_y, bar_w, bar_h = 24, 20, OUT_W - 48, 46
        d.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h],
                            radius=10, fill=(0, 0, 0, 150))
        stage = int(self.rune.stage) if self.rune is not None else 0
        seg_w = (bar_w - 16) / 4
        hits_now = int(self.score.mode_hits[stage]) if self.score is not None else 0
        for i in range(4):
            x0 = bar_x + 8 + i * seg_w + 3
            x1 = x0 + seg_w - 6
            done = i < stage or (i == stage and hits_now >= 5)
            active = (i == stage) and not done
            fill = (0, 170, 70, 220) if done else ((0, 140, 255, 220) if active else (70, 70, 70, 160))
            d.rounded_rectangle([x0, bar_y + 8, x1, bar_y + bar_h - 8], radius=6, fill=fill)
            label = "%d %s" % (i + 1, STAGE_NAME[i][1])
            tw = d.textlength(label, font=self.font_small)
            d.text(((x0 + x1) / 2 - tw / 2, bar_y + 13), label,
                   font=self.font_small, fill=(255, 255, 255, 235))

        # 左侧信息面板
        px, py, pw, ph = 24, 84, 430, 250
        d.rounded_rectangle([px, py, px + pw, py + ph], radius=12, fill=(0, 0, 0, 155))
        y = py + 12
        d.text((px + 16, y), "任务④ 仿真击打", font=self.font_title, fill=(255, 220, 90, 255))
        y += 44
        if self.rune is not None:
            en, cn = STAGE_NAME.get(int(self.rune.stage), ("?", "?"))
            d.text((px + 16, y), "阶段：%s（%s）" % (cn, en), font=self.font, fill=(255, 255, 255, 240))
            y += 32
            d.text((px + 16, y), "本阶段：%d / 5 靶" % min(hits_now, 5),
                   font=self.font, fill=(255, 255, 255, 240))
            y += 32
            d.text((px + 16, y), "总分：%d" % (int(self.score.total) if self.score else 0),
                   font=self.font_big, fill=(120, 255, 140, 255))
            y += 42
            # 五靶灯态
            d.text((px + 16, y), "靶态", font=self.font_small, fill=(200, 200, 200, 240))
            cx = px + 80
            for st in self.rune.target_states:
                col = LIGHT_COLOR.get(int(st), (110, 110, 110))
                cy = y + 9
                d.ellipse([cx, cy - 9, cx + 18, cy + 9], fill=col + (255,))
                cx += 30
            y += 30
            d.text((px + 16, y), "用时 %4.1f s   有效 %d ／ 无效 %d"
                   % (elapsed, self.valid_hits, self.invalid_hits),
                   font=self.font_small, fill=(190, 190, 190, 240))
        else:
            d.text((px + 16, y), "等待 /rune/state …", font=self.font, fill=(255, 160, 160, 240))

        # 命中闪烁
        if self.hit_flash > 0.0 and self.hit_text:
            alpha = int(255 * min(1.0, self.hit_flash * 2))
            tw = d.textlength(self.hit_text, font=self.font_big)
            d.text(((OUT_W - tw) / 2, 150), self.hit_text,
                   font=self.font_big, fill=(90, 255, 120, alpha))

        # 小窗标签
        label = "枪口视角  /camera/image_raw"
        tw = d.textlength(label, font=self.font_small)
        d.rounded_rectangle([OUT_W - INSET_W - 16, OUT_H - INSET_H - 16 - 26,
                             OUT_W - 16, OUT_H - INSET_H - 12], radius=6, fill=(0, 0, 0, 160))
        d.text((OUT_W - INSET_W - 16 + 8, OUT_H - INSET_H - 16 - 26),
               label, font=self.font_small, fill=(255, 255, 255, 230))

        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    def compose(self, elapsed):
        if self.frame_media is None:
            return None
        base = cv2.resize(self.frame_media, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        if self.frame_pov is not None:
            inset = cv2.resize(self.frame_pov, (INSET_W, INSET_H), interpolation=cv2.INTER_AREA)
            x0 = OUT_W - INSET_W - 16
            y0 = OUT_H - INSET_H - 16
            cv2.rectangle(base, (x0 - 2, y0 - 2), (x0 + INSET_W + 1, y0 + INSET_H + 1),
                          (40, 40, 40), 2)
            base[y0:y0 + INSET_H, x0:x0 + INSET_W] = inset
        if elapsed < self.title_sec:
            return self.draw_card(base, mode="title")
        frame = self.draw_hud(base, elapsed)
        if self.done_at is not None:
            frame = self.draw_card(frame, mode="end", elapsed=elapsed)
        return frame

    def draw_card(self, img, mode, elapsed=0.0):
        """片头 / 片尾字幕。"""
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        d = ImageDraw.Draw(pil, "RGBA")
        if mode == "title":
            d.rectangle([0, 0, OUT_W, OUT_H], fill=(0, 0, 0, 120))
            lines = [
                ("ROBOMINI 2027 机甲杯 · 视觉", self.font, (235, 235, 235, 255), 250),
                ("任务④ 仿真环境击打", self.font_huge, (255, 220, 90, 255), 300),
                ("固定靶 → 随机固定靶 → 小能量机关 → 大能量机关", self.font, (220, 220, 220, 255), 400),
            ]
            for text, font, color, y in lines:
                tw = d.textlength(text, font=font)
                d.text(((OUT_W - tw) / 2, y), text, font=font, fill=color)
        else:
            d.rectangle([0, 0, OUT_W, OUT_H], fill=(0, 0, 0, 110))
            hits = list(self.score.mode_hits) if self.score is not None else [0, 0, 0, 0]
            lines = [
                ("四阶段完成", self.font_huge, (120, 255, 140, 255), 210),
                ("总分 %d" % (int(self.score.total) if self.score else 0),
                 self.font_big, (255, 255, 255, 255), 310),
                ("固定靶 %d ／ 随机固定靶 %d ／ 小机关 %d ／ 大机关 %d" % tuple(hits[:4]),
                 self.font, (220, 220, 220, 255), 380),
                ("有效命中 %d 发 ／ 无效 %d 发 ／ 用时 %.1f s"
                 % (self.valid_hits, self.invalid_hits, elapsed),
                 self.font_small, (200, 200, 200, 255), 430),
            ]
            for text, font, color, y in lines:
                tw = d.textlength(text, font=font)
                d.text(((OUT_W - tw) / 2, y), text, font=font, fill=color)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    # ------------------------------------------------------------ 主循环

    def tick(self):
        now = time.time()
        if self.frame_media is None:
            return
        if self.t0 is None:
            self.t0 = now
            self.writer = cv2.VideoWriter(
                self.out_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (OUT_W, OUT_H))
            if not self.writer.isOpened():
                self.get_logger().error("VideoWriter 打不开：%s" % self.out_path)
                raise SystemExit(1)
            self.get_logger().info("开始录制 → %s" % self.out_path)

        elapsed = now - self.t0
        frame = self.compose(elapsed)
        if frame is not None:
            self.writer.write(frame)
            self.frames += 1
        if self.hit_flash > 0.0:
            self.hit_flash -= 1.0 / self.fps

        stage = int(self.rune.stage) if self.rune is not None else 0
        big_done = (self.score is not None and stage >= 3 and int(self.score.mode_hits[3]) >= 5)
        if big_done and self.done_at is None:
            self.done_at = now
            self.get_logger().info("四阶段完成，2 秒后收尾")
        if (self.done_at is not None and now - self.done_at > 2.0) or elapsed > self.max_sec:
            self.get_logger().info("停止录制：%d 帧 / %.1f s" % (self.frames, elapsed))
            self.close()
            raise SystemExit(0)

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/demo_task04.mp4")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--max-sec", type=float, default=150.0)
    ap.add_argument("--title-sec", type=float, default=1.8, help="片头时长（秒），0 为不加片头")
    ap.add_argument("--copy-to", default="", help="录完拷贝到这个路径（可含中文）")
    args = ap.parse_args()

    rclpy.init()
    node = Recorder(args.out, args.fps, args.max_sec, args.title_sec)
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if args.copy_to and os.path.isfile(args.out):
        os.makedirs(os.path.dirname(args.copy_to), exist_ok=True)
        shutil.copyfile(args.out, args.copy_to)
        print("已拷贝到：%s" % args.copy_to)


if __name__ == "__main__":
    main()
