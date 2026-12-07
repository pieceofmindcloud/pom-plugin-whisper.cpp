import { useCallback, useEffect, useState } from "react";
import { hostTerminal, rpc, ui, usePluginI18n } from "../host/runtime";
import { useScreenReady } from "../host/ready";
import { Voice } from "./Voice";

type State = "loading" | "ready" | "error";

type Deployment = {
  deploy_id: string;
  name: string;
  state: State;
  detail: string | null;
  model_path: string;
  gpus: number[];
  in_flight: number;
  seconds_in_state: number;
};

type AudioStatus = {
  runtime: { ready: boolean; version: string | null };
  in_flight: number;
  deployments: Deployment[];
  /** Set when this process has no node around it. */
  error?: string;
  /** Only for the administrator: the servers' own output, never audio or text. */
  log?: string[];
};

const TONE: Record<State, "aqua" | "amber" | "rose"> = {
  loading: "amber",
  ready: "aqua",
  error: "rose",
};

/** How often the screen asks again while it is open. */
const REFRESH_MS = 3000;

function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path;
}

export function Main() {
  const { t } = usePluginI18n();
  const { PageHeader, Panel, PanelHeader, Badge, KeyValue, ErrorState } = ui();
  const [status, setStatus] = useState<AudioStatus | null>(null);
  const [error, setError] = useState<unknown>(null);

  const load = useCallback(() => {
    rpc<AudioStatus>("status").then(
      (reply) => {
        setStatus(reply);
        setError(null);
      },
      setError,
    );
  }, []);

  useEffect(() => {
    load();
    const timer = window.setInterval(load, REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [load]);
  useScreenReady(status !== null || error !== null);

  if (error && !status) {
    return <ErrorState title={t("main.title")} error={error} onRetry={load} />;
  }

  return (
    <div className="pb-page">
      <PageHeader title={t("main.title")} subtitle={t("main.subtitle")} />
      {status === null ? (
        <p className="pb-muted">{t("main.loading")}</p>
      ) : (
        <>
          <Panel>
            <dl className="pb-facts">
              <KeyValue label={t("main.runtime")}>
                {status.runtime.ready ? (status.runtime.version ?? t("main.installed")) : t("main.missing")}
              </KeyValue>
              <KeyValue label={t("main.inFlight")}>{status.in_flight}</KeyValue>
            </dl>
            {status.error ? <p className="pb-detail">{status.error}</p> : null}
          </Panel>
          <Panel>
            <PanelHeader title={t("main.deployments")} />
            {status.deployments.length === 0 ? (
              <p className="pb-detail">{t("main.noDeployments")}</p>
            ) : (
              <table className="pb-table">
                <thead>
                  <tr>
                    <th>{t("main.name")}</th>
                    <th>{t("main.file")}</th>
                    <th>{t("main.gpus")}</th>
                    <th>{t("main.inFlight")}</th>
                    <th>{t("main.state")}</th>
                  </tr>
                </thead>
                <tbody>
                  {status.deployments.map((deployment) => (
                    <tr key={deployment.deploy_id} title={deployment.detail ?? undefined}>
                      <td>{deployment.name}</td>
                      <td className="pb-mono">{fileName(deployment.model_path)}</td>
                      <td>{deployment.gpus.length ? deployment.gpus.join(", ") : t("main.none")}</td>
                      <td>{deployment.in_flight}</td>
                      <td>
                        <Badge tone={TONE[deployment.state]}>{t(`state.${deployment.state}`)}</Badge>
                        {deployment.state === "error" && deployment.detail ? (
                          <div className="pb-error">{deployment.detail}</div>
                        ) : null}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </Panel>
          <Voice />
          {status.log ? <ServerLog lines={status.log} /> : null}
        </>
      )}
    </div>
  );
}

/** The servers' output on the POM's terminal (host 9), or a plain block on an older POM. */
function ServerLog({ lines }: { lines: string[] }) {
  const { t } = usePluginI18n();
  const { Panel, PanelHeader } = ui();
  const Terminal = hostTerminal();
  return (
    <Panel className="pb-log-panel">
      <PanelHeader title={t("main.log")} />
      {Terminal ? (
        <div className="pb-term">
          <Terminal lines={lines} empty={{ title: t("main.none") }} />
        </div>
      ) : (
        <pre className="pb-log">{lines.join("\n") || t("main.none")}</pre>
      )}
    </Panel>
  );
}
