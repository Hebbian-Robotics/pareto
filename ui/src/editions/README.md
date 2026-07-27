# Community UI edition

The open-source UI ships the [`community/`](./community) edition. It provides
dataset browsing, search, analysis, activity history, and Rerun downloads for
every dataset registered with the self-hosted server. It sends no telemetry to
third parties; optional edition integrations are represented by no-op slots.

Vite selects this edition automatically in the exported repository. Core UI
code imports edition-specific slots through the `@edition` alias so the rest of
the application stays independent of distribution policy.

```sh
pnpm build
```
