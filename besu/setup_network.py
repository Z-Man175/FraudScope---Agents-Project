"""Generate the 4-validator QBFT network files.

    python besu/setup_network.py              # native Besu on localhost (default, no Docker)
    python besu/setup_network.py --docker     # layout for besu/docker-compose.yml (Docker subnet)

Native mode (used by besu/start_network.ps1) writes, all gitignored because they hold keys:
    besu/network/genesis.json                 QBFT genesis with the 4 validators in extraData
    besu/network/keys/validator{1..4}/key     node private keys (key.pub = public key)
    besu/network/validator{1..4}/config.toml  per-node Besu config: localhost, RPC 8545-8548,
                                              P2P 30303-30306, validator1 is the bootnode
    besu/network/data/validator{1..4}/        per-node chain data
    besu/network/nodes.json                   node list read by start/stop scripts
    besu/network/accounts.env                 BESU_PRIVATE_KEYS (admin,verifier) for Hardhat deploy,
                                              FRAUDSCOPE_VERIFIER_KEY for the Python bridge, and
                                              FRAUDSCOPE_ADMIN_KEY (lets experiments authorize
                                              one fresh verifier key per memory store)

Docker mode additionally writes `bootnode` and `args` for besu/docker-compose.yml, as before.

Keys and the QBFT extraData are generated here in Python (eth-account + rlp, both installed with
web3), so neither Docker nor Java is needed to create the network. This replaces the earlier
`besu operator generate-blockchain-config` call; the genesis it produces is equivalent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
NET = HERE / "network"
N_VALIDATORS = 4
RPC_BASE, P2P_BASE = 8545, 30303
DOCKER_IP = "172.16.240.1{i}"  # validator i -> 172.16.240.1i (docker-compose subnet)
DOCKER_ARGS = (
    "--data-path=/opt/besu/data --genesis-file=/config/genesis.json --node-private-key-file=/keys/key "
    "--min-gas-price=0 --profile=ENTERPRISE --rpc-http-enabled --rpc-http-host=0.0.0.0 "
    "--rpc-http-api=ETH,NET,QBFT,WEB3,TXPOOL --host-allowlist=* --rpc-http-cors-origins=all --p2p-port=30303"
)
FUNDED_BALANCE = "0x56BC75E2D63100000"  # 100 ETH; gas price is zero, balance only for tooling that checks it


def qbft_extra_data(validators: list[str]) -> str:
    """RLP([32-byte vanity, [validator addresses], no vote, round 0, no seals])."""
    import rlp

    vanity = b"\x00" * 32
    addrs = [bytes.fromhex(a.removeprefix("0x")) for a in validators]
    return "0x" + rlp.encode([vanity, addrs, [], b"", []]).hex()


def _toml_path(p: Path) -> str:
    return p.resolve().as_posix()


def node_config(i: int, genesis: Path, key: Path, data: Path, bootnode: str | None) -> str:
    lines = [
        f'data-path="{_toml_path(data)}"',
        f'genesis-file="{_toml_path(genesis)}"',
        f'node-private-key-file="{_toml_path(key)}"',
        'min-gas-price=0',
        'profile="ENTERPRISE"',
        'rpc-http-enabled=true',
        'rpc-http-host="127.0.0.1"',
        f'rpc-http-port={RPC_BASE + i - 1}',
        'rpc-http-api=["ETH","NET","QBFT","WEB3","TXPOOL"]',
        'host-allowlist=["*"]',
        'rpc-http-cors-origins=["all"]',
        'p2p-host="127.0.0.1"',
        f'p2p-port={P2P_BASE + i - 1}',
        'metrics-enabled=false',
    ]
    if bootnode:
        lines.append(f'bootnodes=["{bootnode}"]')
    return "\n".join(lines) + "\n"


def main() -> None:
    from eth_account import Account
    from eth_keys.datatypes import PrivateKey

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docker", action="store_true", help="also write bootnode/args for besu/docker-compose.yml")
    a = ap.parse_args()

    if NET.exists():
        shutil.rmtree(NET)
    NET.mkdir(parents=True)

    # validator node keys
    validators: list[dict] = []
    for i in range(1, N_VALIDATORS + 1):
        acct = Account.create()
        pk = PrivateKey(bytes(acct.key))
        kdir = NET / "keys" / f"validator{i}"
        kdir.mkdir(parents=True)
        (kdir / "key").write_text("0x" + bytes(acct.key).hex())
        (kdir / "key.pub").write_text(pk.public_key.to_hex())
        validators.append({"name": f"validator{i}", "address": acct.address, "pub": pk.public_key.to_hex().removeprefix("0x")})

    # genesis from qbftConfigFile.json + validators in extraData + funded admin/verifier accounts
    cfg = json.loads((HERE / "qbftConfigFile.json").read_text())
    genesis = dict(cfg["genesis"])
    genesis["extraData"] = qbft_extra_data([v["address"] for v in validators])
    admin, verifier = Account.create(), Account.create()
    genesis["alloc"] = {x.address.removeprefix("0x").lower(): {"balance": FUNDED_BALANCE} for x in (admin, verifier)}
    gpath = NET / "genesis.json"
    gpath.write_text(json.dumps(genesis, indent=2))

    # per-node native config (localhost ports)
    boot = f"enode://{validators[0]['pub']}@127.0.0.1:{P2P_BASE}"
    nodes = []
    for i, v in enumerate(validators, start=1):
        ndir = NET / v["name"]
        ndir.mkdir()
        data = NET / "data" / v["name"]
        data.mkdir(parents=True)
        conf = ndir / "config.toml"
        conf.write_text(node_config(i, gpath, NET / "keys" / v["name"] / "key", data, None if i == 1 else boot))
        nodes.append({"name": v["name"], "address": v["address"], "rpc_port": RPC_BASE + i - 1,
                      "p2p_port": P2P_BASE + i - 1, "config": str(conf.resolve()), "data": str(data.resolve()),
                      "log": str((ndir / "besu.log").resolve())})
    (NET / "nodes.json").write_text(json.dumps({"bootnode": boot, "nodes": nodes}, indent=2))

    if a.docker:
        (NET / "bootnode").write_text(f"enode://{validators[0]['pub']}@{DOCKER_IP.format(i=1)}:30303")
        (NET / "args").write_text(DOCKER_ARGS)

    (NET / "accounts.env").write_text(
        f"BESU_RPC_URL=http://127.0.0.1:{RPC_BASE}\nBESU_CHAIN_ID={genesis['config']['chainId']}\n"
        f"BESU_PRIVATE_KEYS=0x{bytes(admin.key).hex()},0x{bytes(verifier.key).hex()}\n"
        f"FRAUDSCOPE_VERIFIER_KEY=0x{bytes(verifier.key).hex()}\n"
        f"FRAUDSCOPE_ADMIN_KEY=0x{bytes(admin.key).hex()}\n"
    )
    print(f"Network files in {NET}")
    print("Validators: " + ", ".join(v["address"] for v in validators))
    print(f"Admin {admin.address}  Verifier {verifier.address}")
    if a.docker:
        print("Next: docker compose -f besu/docker-compose.yml up -d")
    else:
        print("Next: powershell -ExecutionPolicy Bypass -File besu/start_network.ps1")


if __name__ == "__main__":
    main()
