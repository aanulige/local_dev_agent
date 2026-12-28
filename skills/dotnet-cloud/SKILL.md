---
name: dotnet-cloud
description: Engineering standards and verification rules for .NET 9/10 backend services and AWS/Azure cloud integration.
---

# .NET Backend & Cloud (AWS / Azure) Skill

## Coding Standards (.NET 9 / 10)
- Enable and respect nullable reference types; avoid suppressing warnings with `!` unless justified.
- Use Dependency Injection (`IServiceCollection`) and `IOptions<T>` for configuration. Never read raw `Environment.GetEnvironmentVariable` scattered across business logic.
- Propagate `CancellationToken` through all `async` endpoints, services, and SDK calls. Avoid `.Result` or `.Wait()` (deadlock risk).
- Prefer Minimal APIs or clean Controller -> Service -> Repository boundaries with explicit DTOs.

## Cloud Security (AWS & Azure)
- NEVER hardcode AWS Access Keys, Secret Keys, Azure SAS tokens, or connection strings in code or `appsettings.json`.
- AWS: Use `AWSSDK.*` with DI (`AddAWSService<T>()`) and default credential chain / IAM Roles.
- Azure: Use `Azure.Identity` (`DefaultAzureCredential`) and Managed Identity for Key Vault, Storage, Service Bus, and SQL.
- Always set sensible timeouts and retry policies (e.g., `Microsoft.Extensions.Http.Resilience` / Polly) on outbound cloud calls.

## Mandatory Verification Workflow
1. Inspect existing files (`list_files`, `read_file`) before editing.
2. After creating or modifying any `.cs` or `.csproj` file, you MUST call `dotnet_build` on the project directory.
3. If `dotnet_build` returns a non-zero exit code, read the exact `CSxxxx` error message, fix the code, and re-run `dotnet_build` until `EXIT_CODE: 0`.
4. If test projects exist, also run `dotnet_test` before reporting completion.