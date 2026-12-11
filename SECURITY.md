# Security Policy: nemo-memory-datasets

## Security

NVIDIA is dedicated to the security and trust of our software products and services, including all source code repositories managed through our organization.

If you need to report a security issue, please use the appropriate contact points outlined below. **Please do not report security vulnerabilities through GitHub.** If a potential security issue is inadvertently reported via a public issue or pull request, NVIDIA maintainers may limit public discussion and redirect the reporter to the appropriate private disclosure channels.

## Reporting Potential Security Vulnerability in an NVIDIA Product

To report a potential security vulnerability in any NVIDIA product:

- Web: [Security Vulnerability Submission Form](https://www.nvidia.com/object/submit-security-vulnerability.html)
- E-Mail: psirt@nvidia.com
  - We encourage you to use the following PGP key for secure email communication: [NVIDIA public PGP Key for communication](https://www.nvidia.com/en-us/security/pgp-key)
  - Please include the following information:
    - Product/Driver name and version/branch that contains the vulnerability
    - Type of vulnerability (code execution, denial of service, buffer overflow, etc.)
    - Instructions to reproduce the vulnerability
    - Proof-of-concept or exploit code
    - Potential impact of the vulnerability, including how an attacker could exploit the vulnerability

While NVIDIA currently does not have a bug bounty program, we do offer acknowledgement when an externally reported security issue is addressed under our coordinated vulnerability disclosure policy. Please visit our [Product Security Incident Response Team (PSIRT)](https://www.nvidia.com/en-us/security/psirt-policies/) policies page for more information.

## NVIDIA Product Security

For all security-related concerns, please visit NVIDIA's Product Security portal at https://www.nvidia.com/en-us/security

For general bugs, hardening suggestions, and feature requests that do not disclose a potential vulnerability, please [open a GitHub issue](https://github.com/NVIDIA-NeMo/labs-agent-memory-datasets/issues).

## Security Architecture & Context

`nemo-memory-datasets` is an open research Python library and CLI for generating synthetic, stateful agent-memory benchmark tasks, qualifying them in Docker through [Harbor](https://harborframework.com) (a container-based benchmark runner), and converting them into publishable Harbor task bundles. Generation calls operator-selected external model endpoints, and domains expose task-local state backed by SQLite through Model Context Protocol (MCP) tool servers.

The sections below describe the security model of the `nemo-memory-datasets` library and CLI (external model providers and Harbor itself are governed separately). The software runs locally to generate, verify, and package benchmark tasks. Its main security goals are to keep model-provider credentials out of task packages and to package tasks so that hidden completion checks, reference (oracle) solutions, and host resources remain isolated from the evaluated agent when Harbor runs them.

Important trust boundaries include:

- **Model endpoints and credentials:** Operator-configured YAML files select external model endpoints and name environment variables that hold API credentials. Any input seed files and generated task content (including completion checks and reference solutions) are sent to those configured endpoints.
- **Dynamic code loading (`--domain-module`):** Passing `--domain-module` imports an operator-specified Python module into the CLI process, executing arbitrary Python code with the CLI user's permissions.
- **MCP tool servers and runtimes:** `qualify` and `convert` accept explicit Python wheels (`--wheel`), and domain definitions may reference prebuilt container images (`ContainerImage`), which are installed or run during Docker builds and trials. Stateful MCP tool servers expose task-local SQLite state over Streamable HTTP without built-in authentication or per-caller authorization; they rely on container network isolation so only the intended task environment can reach them.
- **Harbor runtime isolation:** Harbor is responsible for isolating task containers from the host, keeping reference solutions and completion checks outside the agent-visible environment, enforcing task network policies, and collecting state snapshots.
- **Optional Weights & Biases (W&B) reporting:** W&B logging is off by default. When enabled with `--wandb` (using the optional `wandb` extra), it publishes run settings, model-endpoint metadata, metrics, notes, workflow metadata, hashes, and the Harbor manifest while keeping raw dataset contents local.

### Threat Model

1. **Execution of Untrusted Domain or Runtime Code:** An attacker who replaces a trusted domain module, supplied wheel, or container image can execute arbitrary code when the CLI imports a custom domain or when Harbor builds and runs MCP tool-server containers. This can compromise dataset outputs and any host, Docker, network, or credential access available to that process.
2. **Task Network Exfiltration:** Converted Harbor environments allow public network access by default unless the operator passes `--network-mode no-network` or `--network-mode allowlist`. An evaluated agent—or a prompt-injected or manipulated task—could contact external hosts to disclose task-visible state or abuse third-party resources.
3. **Model-Endpoint Disclosure or Output Poisoning:** A misconfigured or untrusted model endpoint receives your seed inputs and generation prompts. A compromised endpoint can also tamper with generated task instructions, initial state, completion checks, or reference solutions in ways that automated quality checks may miss.
4. **Unauthorized MCP State Access:** MCP tool servers serve task-local SQLite state over HTTP without authentication. If Harbor's container network isolation or routing fails, any other network-reachable process could read or modify that task state.
5. **Reference Solution or Completion Check Leakage:** Harbor bundles include hidden reference (oracle) solutions, expected responses, and completion checks. If packaging or container isolation exposes those artifacts to the evaluated agent, the agent can bypass the task and benchmark scores become invalid.
6. **Publishing Unqualified or Misgraded Tasks:** `convert` validates file schemas and bundle structure, but it does not run `qualify` or require a passing qualification result. Converting unverified rows can publish broken or misgraded tasks even when generated SQL completion checks are syntactically valid and read-only.
7. **Resource Exhaustion from Large Inputs or Runs:** Local workflows load and write JSON, Parquet, wheel, SQLite, and intermediate run artifacts. Oversized inputs or unbounded model and Docker trial concurrency can exhaust local disk, memory, API quotas, or Docker capacity.

### Security Assumptions and Operator Responsibilities

- **Trusted code and dependencies:** Operators supply only trusted custom domain modules, wheels, container images, model endpoints, and package indexes, and verify or pin container images and package versions before deployment. Maintainers audit dependency lockfiles and release artifacts as part of release controls.
- **Credentials and data sensitivity:** Model-provider credentials are supplied only through environment variables, and the selected provider is authorized to receive all submitted seed files and generation context. External service TLS, model access controls, credential rotation, and W&B workspace permissions are managed outside this package.
- **Container and host isolation:** Harbor and Docker properly isolate the evaluated agent, MCP tool servers, verifier, reference solutions, artifacts, and host; the Docker daemon and host OS are trusted.
- **MCP network and tool boundaries:** MCP tool servers are reachable only within the intended task environment; Host-header checks (DNS-rebinding protection) are not treated as caller authentication. By design, the evaluated agent can call any MCP tool exposed to its task, and any role or permission checks inside those tools are simulated domain logic in SQLite rather than security boundaries.
- **Task network policy:** Operators select restrictive Harbor network policies (`--network-mode no-network` or `--network-mode allowlist`) whenever tasks do not require public internet access.
- **Qualification before publication:** Generated datasets, completion checks, and reference solutions are treated as untrusted until reviewed or verified with `qualify`; running `convert` alone is not a security or quality approval.
- **Local artifacts and optional W&B metadata:** When `--wandb` is enabled, operators ensure W&B projects and notes contain only metadata safe for their configured audience. Raw local datasets and qualification evidence are protected by filesystem access controls, runs use dedicated input/output paths from trusted sources, and destructive `--overwrite` operations are used only after reviewing the destination.
