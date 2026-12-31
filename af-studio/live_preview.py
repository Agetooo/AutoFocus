"""Mirror an existing unicast H.264/RTP stream without opening the camera sensor."""

import ipaddress
import queue
import re
import shlex
import struct
import subprocess
import threading
import time

from camera_ssh import NO_CONSOLE, ssh_args


def udp_payloads(source):
    header = source.read(24)
    byte_order = {b"\xd4\xc3\xb2\xa1": "<", b"\xa1\xb2\xc3\xd4": ">",
                  b"\x4d\x3c\xb2\xa1": "<", b"\xa1\xb2\x3c\x4d": ">"}.get(header[:4])
    if len(header) != 24 or not byte_order or struct.unpack_from(byte_order + "I", header, 20)[0] != 1:
        raise ValueError("No Ethernet PCAP header received from camera")
    while record := source.read(16):
        if len(record) != 16:
            raise ValueError("Truncated PCAP record")
        size = struct.unpack_from(byte_order + "I", record, 8)[0]
        if size > 65536:
            raise ValueError("Oversized PCAP record")
        packet = source.read(size)
        if len(packet) != size:
            raise ValueError("Truncated PCAP payload")
        offset = 14
        ether_type = packet[12:14]
        while ether_type in (b"\x81\x00", b"\x88\xa8"):
            ether_type = packet[offset + 2:offset + 4]
            offset += 4
        ip = packet[offset:]
        if ether_type != b"\x08\x00" or len(ip) < 20 or ip[9] != 17:
            continue
        if int.from_bytes(ip[6:8], "big") & 0x3fff:
            continue
        udp = ip[(ip[0] & 15) * 4:]
        size = int.from_bytes(udp[4:6], "big")
        if 8 <= size <= len(udp):
            yield udp[8:size]


def h264_units(payloads, payload_type):
    fragmented = None
    previous = None
    for packet in payloads:
        if len(packet) < 12 or packet[0] >> 6 != 2 or packet[1] & 127 != payload_type:
            continue
        seq = int.from_bytes(packet[2:4], "big")
        if previous is not None and seq != (previous + 1) % 65536:
            fragmented = None
        previous = seq
        offset = 12 + 4 * (packet[0] & 15)
        if packet[0] & 16:
            if len(packet) < offset + 4:
                continue
            offset += 4 + 4 * int.from_bytes(packet[offset + 2:offset + 4], "big")
        end = len(packet) - (packet[-1] if packet[0] & 32 else 0)
        data = packet[offset:end]
        if not data:
            continue
        kind = data[0] & 31
        if 1 <= kind <= 23:
            fragmented = None
            yield data
        elif kind == 24:
            fragmented = None
            cursor = 1
            while cursor + 2 <= len(data):
                size = int.from_bytes(data[cursor:cursor + 2], "big")
                cursor += 2
                if not size or cursor + size > len(data):
                    break
                yield data[cursor:cursor + size]
                cursor += size
        elif kind == 28 and len(data) > 2:
            if data[1] & 128:
                fragmented = bytearray([(data[0] & 224) | (data[1] & 31)])
            if fragmented is None:
                continue
            fragmented.extend(data[2:])
            if len(fragmented) > 8 * 1024 * 1024:
                fragmented = None
            elif data[1] & 64:
                yield fragmented
                fragmented = None


class LivePreview:
    def __init__(self, settings, width, height):
        import imageio_ffmpeg

        ip = str(ipaddress.IPv4Address(settings["ip"]))
        target = str(ipaddress.IPv4Address(settings["rtp_destination"]))
        interface = settings["interface"]
        port, payload_type = settings["rtp_port"], settings["payload_type"]
        if (not re.fullmatch(r"[A-Za-z0-9_.-]+", interface) or
                not 1 <= port <= 65535 or not 0 <= payload_type <= 127):
            raise ValueError("Invalid camera preview settings")
        self.frames = queue.Queue(maxsize=1)
        self.size = (width, height)
        self.frame_ready = threading.Condition()
        self.latest = None
        self.error = None
        self.closed = threading.Event()
        packet_filter = f"ip and udp and src host {ip} and dst host {target} and dst port {port}"
        command = shlex.join(["tcpdump", "-p", "-i", interface, "-U", "-s", "0",
                              "-w", "-", packet_filter])
        self.ssh = subprocess.Popen(
            [*ssh_args(ip, settings["user"], settings.get("ssh_port", 22),
                       settings.get("identity"), batch=True), command],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=NO_CONSOLE)
        try:
            self.decode = subprocess.Popen(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                 "-probesize", "32768", "-analyzeduration", "0", "-threads", "1",
                 "-flags", "low_delay", "-f", "h264", "-i", "pipe:0",
                 "-an", "-vf", f"scale={width}:{height}", "-pix_fmt", "rgb24",
                 "-f", "rawvideo", "pipe:1"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=NO_CONSOLE)
        except BaseException:
            self.ssh.terminate()
            self.ssh.wait()
            self.ssh.stdout.close()
            raise
        self.workers = [
            threading.Thread(target=self._feed, args=(payload_type,), daemon=True),
            threading.Thread(target=self._receive, args=(width * height * 3,), daemon=True),
        ]
        for worker in self.workers:
            worker.start()

    def _feed(self, payload_type):
        try:
            for unit in h264_units(udp_payloads(self.ssh.stdout), payload_type):
                self.decode.stdin.write(b"\x00\x00\x00\x01")
                self.decode.stdin.write(unit)
                self.decode.stdin.flush()
            if not self.closed.is_set():
                self.error = "Camera RTP stream ended"
        except (OSError, ValueError) as error:
            if not self.closed.is_set():
                self.error = str(error)
        finally:
            try:
                self.decode.stdin.close()
            except OSError:
                pass

    def _receive(self, size):
        while not self.closed.is_set():
            frame = self.decode.stdout.read(size)
            if len(frame) != size:
                if not self.closed.is_set() and self.error is None:
                    self.error = "H.264 preview decoder stopped"
                with self.frame_ready:
                    self.frame_ready.notify_all()
                return
            with self.frame_ready:
                self.latest = (time.monotonic(), frame)
                self.frame_ready.notify_all()
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            self.frames.put_nowait(frame)

    def wait_frame(self, after, timeout):
        with self.frame_ready:
            available = self.frame_ready.wait_for(
                lambda: (self.latest is not None and self.latest[0] > after)
                or self.error is not None or self.closed.is_set(), timeout=timeout)
            if self.error or self.closed.is_set() or not available:
                raise OSError(self.error or "No fresh camera frame; check if the RTP stream is running")
            return self.latest

    def close(self):
        self.closed.set()
        with self.frame_ready:
            self.frame_ready.notify_all()
        for process in (self.ssh, self.decode):
            if process.poll() is None:
                process.terminate()
        for process in (self.ssh, self.decode):
            process.wait()
        for worker in self.workers:
            worker.join()
        self.ssh.stdout.close()
        self.decode.stdout.close()
