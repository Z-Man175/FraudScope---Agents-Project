// Deploys FraudMemoryRegistry and writes deployments/<network>.json (address + ABI),
// which the Python bridge (src/chain/client.py) reads.
//
// Roles:
//   signer #0 = admin (DEFAULT_ADMIN_ROLE), can grant/revoke verifiers
//   signer #1 = authorized verifier (ground-truth oracle during testing)
// Extra verifiers can be passed as VERIFIER_ADDRESSES=0xabc,0xdef
const fs = require("fs");
const path = require("path");
const hre = require("hardhat");

async function main() {
  const signers = await hre.ethers.getSigners();
  const admin = signers[0];
  const verifier = signers[1] || signers[0];

  const Registry = await hre.ethers.getContractFactory("FraudMemoryRegistry", admin);
  const registry = await Registry.deploy(admin.address);
  await registry.waitForDeployment();
  const address = await registry.getAddress();

  const role = await registry.VERIFIER_ROLE();
  const extra = (process.env.VERIFIER_ADDRESSES || "")
    .split(",")
    .map((a) => a.trim())
    .filter(Boolean);
  const verifiers = [verifier.address, ...extra];
  for (const v of verifiers) {
    await (await registry.grantRole(role, v)).wait();
  }

  const artifact = await hre.artifacts.readArtifact("FraudMemoryRegistry");
  const { chainId } = await hre.ethers.provider.getNetwork();
  const out = {
    network: hre.network.name,
    chainId: Number(chainId),
    address,
    admin: admin.address,
    verifiers,
    deployedAt: new Date().toISOString(),
    abi: artifact.abi,
  };
  const dir = path.join(__dirname, "..", "deployments");
  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, `${hre.network.name}.json`);
  fs.writeFileSync(file, JSON.stringify(out, null, 2));
  console.log(`FraudMemoryRegistry deployed at ${address} on ${hre.network.name} (chainId ${chainId})`);
  console.log(`Verifiers: ${verifiers.join(", ")}`);
  console.log(`Wrote ${file}`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
