"""Connect to a Linux camera and upload AF profiles using OpenSSH."""

import argparse
import ipaddress
import re
import shlex
import struct
import subprocess
import sys
import zlib
from pathlib import Path, PurePosixPath

NO_CONSOLE = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def read_profile(path):
    with path.open("rb") as source:
        data = source.read(65537)
    if not 24 <= len(data) <= 65536:
        raise ValueError("Invalid AFCF size")
    magic, major, minor, header, flags, size, crc, _ = struct.unpack_from("<4sHHHHIII", data)
    if (magic, major, header, size) != (b"AFCF", 1, 24, len(data)) or minor not in (0, 1) or flags > 1:
        raise ValueError("Invalid AFCF header")
    if zlib.crc32(data[:16] + bytes(4) + data[20:]) != crc:
        raise ValueError("AFCF CRC mismatch")
    return data


def remote_path(value):
    path = PurePosixPath(value)
    if (not value.startswith("/") or value.startswith("//") or value.endswith("/")
            or ".." in path.parts or not path.name):
        raise argparse.ArgumentTypeError("Use an absolute Linux file path, without '..'")
    if any(ord(char) < 32 for char in value):
        raise argparse.ArgumentTypeError("Invalid character in remote file path")
    return str(path)


def ssh_args(ip, user, port=22, identity=None, batch=False):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", user):
        raise ValueError("Invalid SSH user")
    ip = str(ipaddress.ip_address(ip))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid SSH port")
    policy = "yes" if batch else "ask"
    ssh = ["ssh", "-T", "-o", "ConnectTimeout=8", "-o", f"StrictHostKeyChecking={policy}",
           "-p", str(port), "-l", user]
    if batch:
        ssh.extend(["-o", "BatchMode=yes"])
    if identity:
        ssh.extend(["-i", str(identity)])
    return [*ssh, ip]


def invoke(args, command, data=None):
    ssh = ssh_args(args.ip, args.user, args.port, args.identity)
    return subprocess.run([*ssh, command], input=data, check=False).returncode


def upload_command(destination):
    quote = shlex.quote
    # mktemp nằm cùng thư mục để rename chỉ diễn ra sau khi nhận đủ dữ liệu.
    return (
        "set -eu; umask 077; dest=" + quote(destination) + "; expected=$1; "
        'tmp=$(mktemp "${dest}.XXXXXX"); '
        "trap 'rm -f -- \"$tmp\"' EXIT; "
        'cat > "$tmp"; actual=$(wc -c < "$tmp"); '
        'test "$actual" -eq "$expected"; test ! -d "$dest"; '
        'mv -f -- "$tmp" "$dest"; printf "Uploaded %s\\n" "$dest"'
    )


def upload_request(destination, data):
    command = "sh -c " + shlex.quote(upload_command(remote_path(destination)))
    return command + " af-upload " + str(len(data))


def studio_request(settings, command, data=None):
    ssh = ssh_args(settings["ip"], settings["user"], settings["ssh_port"],
                   settings.get("identity"), batch=True)
    result = subprocess.run([*ssh, command], input=data if data is not None else b"",
                            capture_output=True, timeout=20, creationflags=NO_CONSOLE)
    if result.returncode:
        raise OSError(result.stderr.decode(errors="replace").strip()
                      or f"Camera command failed ({result.returncode})")
    return result.stdout.decode(errors="replace").strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--identity", type=Path, help="OpenSSH private-key file")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="Check camera SSH connectivity")
    upload = actions.add_parser("upload", help="Upload an exported AFCF profile")
    upload.add_argument("profile", type=Path)
    upload.add_argument("--remote-config", type=remote_path, default="/tmp/af-demo.afcfg")
    run = actions.add_parser("simulate", help="Run the Linux simulation binary on the camera")
    run.add_argument("--remote-config", type=remote_path, default="/tmp/af-demo.afcfg")
    run.add_argument("--remote-runtime", type=remote_path, default="/usr/local/bin/af_runtime")
    args = parser.parse_args(argv)
    try:
        if args.action == "check":
            return invoke(args, "printf 'SSH OK\\n'; uname -m")
        if args.action == "upload":
            data = read_profile(args.profile)
            return invoke(args, upload_request(args.remote_config, data), data)
        command = shlex.join([args.remote_runtime, "--simulate", args.remote_config])
        return invoke(args, command)
    except (ValueError, OSError) as error:
        print("SSH: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
