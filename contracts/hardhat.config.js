require("@nomicfoundation/hardhat-toolbox");

// Besu QBFT network (see ../besu/README.md). Keys come from the environment so no
// private key is ever committed. Besu runs with a zero base fee.
const besuKeys = (process.env.BESU_PRIVATE_KEYS || "")
  .split(",")
  .map((k) => k.trim())
  .filter(Boolean);

/** @type import('hardhat/config').HardhatUserConfig */
module.exports = {
  solidity: {
    version: "0.8.24",
    settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: "cancun" },
  },
  networks: {
    hardhat: { chainId: 31337 },
    localhost: { url: "http://127.0.0.1:8545", chainId: 31337 },
    besu: {
      url: process.env.BESU_RPC_URL || "http://127.0.0.1:8545",
      chainId: Number(process.env.BESU_CHAIN_ID || 1337),
      accounts: besuKeys,
      gasPrice: 0,
    },
  },
};
