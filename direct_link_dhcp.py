#!/usr/bin/env python3
"""Offer a one-device DHCP lease to the camera on a direct Ethernet link.

Run this only when the camera is plugged directly into the Mac Ethernet adapter
and has no router/PoE switch DHCP server. It requires sudo/root privileges.
"""

from __future__ import annotations

import argparse
import socket
import struct
import subprocess
import time


IP_BOUND_IF = 25  # macOS IP_BOUND_IF socket option.


def ip_bytes(ip: str) -> bytes:
    return socket.inet_aton(ip)


def parse_mac(mac: str) -> bytes:
    return bytes.fromhex(mac.replace(":", "").replace("-", ""))


def dhcp_options(dhcp_type: int, server_ip: str, router_ip: str, dns_ip: str, lease_seconds: int) -> bytes:
    data = bytearray()

    def add(code: int, value: bytes) -> None:
        data.extend([code, len(value)])
        data.extend(value)

    add(53, bytes([dhcp_type]))
    add(54, ip_bytes(server_ip))
    add(1, ip_bytes("255.255.255.0"))
    add(3, ip_bytes(router_ip))
    add(6, ip_bytes(dns_ip))
    add(51, struct.pack("!I", lease_seconds))
    add(58, struct.pack("!I", lease_seconds // 2))
    add(59, struct.pack("!I", int(lease_seconds * 0.875)))
    data.append(255)
    return bytes(data)


def message_type(options: bytes) -> int | None:
    i = 0
    while i < len(options):
        code = options[i]
        if code == 255:
            break
        if code == 0:
            i += 1
            continue
        if i + 1 >= len(options):
            break
        length = options[i + 1]
        value = options[i + 2 : i + 2 + length]
        if code == 53 and value:
            return value[0]
        i += 2 + length
    return None


def build_reply(packet: bytes, dhcp_type: int, client_ip: str, server_ip: str, dns_ip: str, lease_seconds: int) -> bytes:
    bootp = bytearray(240)
    bootp[0] = 2
    bootp[1] = 1
    bootp[2] = 6
    bootp[3] = 0
    bootp[4:8] = packet[4:8]
    bootp[10:12] = packet[10:12]
    bootp[16:20] = ip_bytes(client_ip)
    bootp[20:24] = ip_bytes(server_ip)
    bootp[28:34] = packet[28:34]
    bootp[236:240] = b"\x63\x82\x53\x63"
    return bytes(bootp) + dhcp_options(dhcp_type, server_ip, server_ip, dns_ip, lease_seconds)


def ensure_alias(interface: str, server_ip: str) -> None:
    subprocess.run(
        ["ifconfig", interface, "inet", server_ip, "netmask", "255.255.255.0", "alias"],
        check=False,
    )


def serve_once(args: argparse.Namespace) -> int:
    camera_mac = parse_mac(args.camera_mac)
    ensure_alias(args.interface, args.server_ip)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.setsockopt(socket.IPPROTO_IP, IP_BOUND_IF, struct.pack("I", socket.if_nametoindex(args.interface)))
    sock.bind(("", 67))
    sock.settimeout(args.timeout)

    print(f"Listening on {args.interface}; offering {args.client_ip} to {args.camera_mac}", flush=True)
    deadline = time.monotonic() + args.timeout
    acked = False
    while time.monotonic() < deadline and not acked:
        try:
            packet, _addr = sock.recvfrom(2048)
        except socket.timeout:
            break
        if len(packet) < 240 or packet[28:34] != camera_mac:
            continue

        msg_type = message_type(packet[240:])
        print(f"DHCP message type {msg_type} from camera", flush=True)
        if msg_type == 1:
            reply_type = 2  # Offer
        else:
            reply_type = 5  # Ack
            acked = msg_type == 3

        payload = build_reply(packet, reply_type, args.client_ip, args.server_ip, args.dns, args.lease_seconds)
        sock.sendto(payload, ("255.255.255.255", 68))
        print("sent", "offer" if reply_type == 2 else "ack", flush=True)

    sock.close()
    if not acked:
        print("No DHCP request/ack completed. Power-cycle the camera and rerun if needed.")
        return 1
    print(f"Camera should now be reachable at {args.client_ip}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Temporary DHCP for direct camera link.")
    parser.add_argument("--interface", default="en10")
    parser.add_argument("--camera-mac", default="f4:00:00:06:aa:0b")
    parser.add_argument("--server-ip", default="192.168.50.1")
    parser.add_argument("--client-ip", default="192.168.50.2")
    parser.add_argument("--dns", default="8.8.8.8")
    parser.add_argument("--lease-seconds", type=int, default=3600)
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(serve_once(parse_args()))
