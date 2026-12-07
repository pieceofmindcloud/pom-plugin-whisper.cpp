import { useCallback, useEffect, useRef, useState } from "react";
import { audioModels, chatSend, rpc, transcribe, ui, usePluginI18n } from "../host/runtime";
import { encodeWav } from "../voice/audio";
import { recordTake, VoiceListener, type Command, type VoiceSettings, type VoiceState } from "../voice/listener";
import { variantsFrom } from "../voice/wake";

type Target = {
  kind: "chat" | "plugin" | "tool";
  code: string;
  tool: string;
  argument: string;
  prefix: string;
  submit: boolean;
};

type Config = VoiceSettings & { target: Target };

type PluginTarget = {
  code: string;
  running: boolean;
  tools: Array<{ name: string; description: string; arguments: string[] }>;
};

type Delivery = { state?: "sending" | "sent" | "error"; error?: unknown };

const TAKES = 3;

const STATE_TONE: Record<VoiceState, "neutral" | "aqua" | "amber" | "iris" | "rose"> = {
  off: "neutral",
  listening: "aqua",
  heard: "iris",
  recording: "iris",
  transcribing: "amber",
  error: "rose",
};

/** Voice commands: wake word, the personal enrollment, where the text goes. */
export function Voice() {
  const { t } = usePluginI18n();
  const { Panel, PanelHeader, Button, Badge } = ui();
  const [config, setConfig] = useState<Config | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [plugins, setPlugins] = useState<PluginTarget[]>([]);
  const [state, setState] = useState<VoiceState>("off");
  /** A listener is running (its state may be `error` while it retries). */
  const [running, setRunning] = useState(false);
  const [detail, setDetail] = useState<string>("");
  const [last, setLast] = useState<Command | null>(null);
  const [delivery, setDelivery] = useState<Delivery>({});
  const [saved, setSaved] = useState(true);
  const [takes, setTakes] = useState<string[] | null>(null);
  const [error, setError] = useState<string>("");
  const listener = useRef<VoiceListener | null>(null);
  const configRef = useRef<Config | null>(null);
  configRef.current = config;

  useEffect(() => {
    rpc<{ config: Config }>("voice.config").then((reply) => setConfig(reply.config), (e) => setError(String(e)));
    rpc<{ plugins: PluginTarget[] }>("voice.targets").then((reply) => setPlugins(reply.plugins ?? []), () => {});
    audioModels().then(setModels, (e) => setError(e instanceof Error ? e.message : String(e)));
    return () => listener.current?.stop();
  }, []);

  const change = (patch: Partial<Config>) => {
    setConfig((current) => (current ? { ...current, ...patch } : current));
    setSaved(false);
  };
  const changeTarget = (patch: Partial<Target>) => {
    setConfig((current) => (current ? { ...current, target: { ...current.target, ...patch } } : current));
    setSaved(false);
  };

  const save = useCallback(async (next?: Config) => {
    const value = next ?? configRef.current;
    if (!value) return;
    const reply = await rpc<{ config: Config }>("voice.config", { config: value });
    setConfig(reply.config);
    listener.current?.update(reply.config);
    setSaved(true);
  }, []);

  const deliver = useCallback(async (command: Command) => {
    setLast(command);
    const target = configRef.current?.target;
    if (!target) return;
    if (target.kind === "chat") {
      const text = target.prefix ? `${target.prefix} ${command.text}` : command.text;
      setDelivery(chatSend(text, target.submit) ? { state: "sent" } : { state: "error", error: t("voice.noChat") });
      return;
    }
    const reply = await rpc<{ error?: string }>("voice.deliver", { transcript: command });
    if (reply.error) return setDelivery({ state: "error", error: reply.error });
    setDelivery({ state: "sending" });
    window.setTimeout(() => {
      rpc<{ last_delivery: Delivery }>("voice.config").then((r) => setDelivery(r.last_delivery ?? {}), () => {});
    }, 1500);
  }, [t]);

  const toggle = async () => {
    if (!config) return;
    if (listener.current) {
      listener.current.stop();
      listener.current = null;
      setRunning(false);
      setState("off");
      setDetail("");
      return;
    }
    if (!saved) await save();
    const next = new VoiceListener(
      configRef.current!,
      transcribe,
      (s, d) => {
        setState(s);
        setDetail(d ?? "");
      },
      (command) => void deliver(command),
    );
    listener.current = next;
    setRunning(true);
    try {
      await next.start();
    } catch (e) {
      // The microphone never opened: nothing is listening, so the button
      // offers to start again instead of a stop that would retry the start.
      next.stop();
      listener.current = null;
      setRunning(false);
      setState("error");
      setDetail(e instanceof Error ? e.message : String(e));
    }
  };

  /** Records the wake word three times and keeps how Whisper spelled each take. */
  const enroll = async () => {
    if (!config?.model || config.wake_words.length === 0) return;
    const heard: string[] = [];
    setTakes(heard);
    try {
      for (let take = 0; take < TAKES; take += 1) {
        setDetail(t("voice.sayTake", { n: take + 1, of: TAKES, word: config.wake_words[0] }));
        const samples = await recordTake(config.sensitivity);
        const reply = await transcribe(encodeWav(samples), config.model, config.language);
        heard.push(reply.text.trim());
        setTakes([...heard]);
      }
      const variants = Array.from(new Set([...config.variants, ...variantsFrom(heard, config.wake_words)]));
      const next = { ...config, variants };
      setConfig(next);
      await save(next);
      setDetail(t("voice.enrolled"));
    } catch (e) {
      setDetail(e instanceof Error ? e.message : String(e));
    }
  };

  if (!config) {
    return error ? <p className="pb-detail">{error}</p> : null;
  }
  const chosen = plugins.find((p) => p.code === config.target.code);
  const tool = chosen?.tools.find((x) => x.name === config.target.tool);
  const listening = running;

  return (
    <Panel>
      <PanelHeader
        title={t("voice.title")}
        subtitle={t("voice.subtitle")}
        actions={
          <div className="pb-row">
            <Badge tone={STATE_TONE[state]}>{t(`voice.state.${state}`)}</Badge>
            <Button variant={listening ? "danger" : "primary"} size="sm" disabled={!config.model || config.wake_words.length === 0} onClick={() => void toggle()}>
              {listening ? t("voice.stop") : t("voice.start")}
            </Button>
          </div>
        }
      />
      <div className="pb-form">
        {detail ? <p className="pb-note">{detail}</p> : null}
        {error ? <p className="pb-error">{error}</p> : null}

        <label className="pb-field">
          <span>{t("voice.wakeWords")}</span>
          <input
            className="pb-input"
            value={config.wake_words.join(", ")}
            placeholder="Jarvis, Alexa"
            onChange={(e) => change({ wake_words: e.target.value.split(",").map((w) => w.trim()).filter(Boolean) })}
          />
          <small>{t("voice.wakeWordsHint")}</small>
        </label>

        <div className="pb-field">
          <span>{t("voice.enrollTitle")}</span>
          <small>{t("voice.enrollHint")}</small>
          <div className="pb-row">
            <Button size="sm" disabled={!config.model || config.wake_words.length === 0 || listening} onClick={() => void enroll()}>
              {t("voice.enroll")}
            </Button>
            {config.variants.length > 0 ? (
              <Button size="sm" variant="ghost" onClick={() => change({ variants: [] })}>
                {t("voice.clearVariants")}
              </Button>
            ) : null}
          </div>
          {takes && takes.length > 0 ? (
            <ul className="pb-list">{takes.map((take, i) => <li key={i}>“{take}”</li>)}</ul>
          ) : null}
          {config.variants.length > 0 ? (
            <div className="pb-row">{config.variants.map((v) => <Badge key={v} tone="iris">{v}</Badge>)}</div>
          ) : null}
        </div>

        <div className="pb-grid">
          <label className="pb-field">
            <span>{t("voice.model")}</span>
            <select className="pb-input" value={config.model} onChange={(e) => change({ model: e.target.value })}>
              <option value="">{models.length ? t("voice.pickModel") : t("voice.noModel")}</option>
              {models.map((m) => <option key={m} value={m}>{m}</option>)}
            </select>
          </label>
          <label className="pb-field">
            <span>{t("voice.language")}</span>
            <input className="pb-input" value={config.language} placeholder="auto" onChange={(e) => change({ language: e.target.value.trim() })} />
          </label>
          <label className="pb-field">
            <span>{t("voice.sensitivity", { value: Math.round(config.sensitivity * 100) })}</span>
            <input type="range" min={0} max={1} step={0.05} value={config.sensitivity} onChange={(e) => change({ sensitivity: Number(e.target.value) })} />
          </label>
          <label className="pb-field">
            <span>{t("voice.silence")}</span>
            <input className="pb-input" type="number" min={400} max={5000} step={100} value={config.silence_ms} onChange={(e) => change({ silence_ms: Number(e.target.value) })} />
          </label>
        </div>

        <div className="pb-grid">
          <label className="pb-field">
            <span>{t("voice.target")}</span>
            <select
              className="pb-input"
              value={config.target.kind === "chat" ? "chat" : `${config.target.kind}:${config.target.code}`}
              onChange={(e) => {
                const [kind, code = ""] = e.target.value.split(":");
                const first = plugins.find((p) => p.code === code)?.tools[0];
                changeTarget({
                  kind: kind as Target["kind"],
                  code,
                  tool: kind === "tool" ? first?.name ?? "" : "",
                  argument: kind === "tool" ? first?.arguments[0] ?? "" : "",
                });
              }}
            >
              <option value="chat">{t("voice.targetChat")}</option>
              {plugins.map((p) => (
                <option key={`plugin:${p.code}`} value={`plugin:${p.code}`}>{t("voice.targetEvent", { code: p.code })}</option>
              ))}
              {plugins.filter((p) => p.tools.length > 0).map((p) => (
                <option key={`tool:${p.code}`} value={`tool:${p.code}`}>{t("voice.targetTool", { code: p.code })}</option>
              ))}
            </select>
          </label>

          {config.target.kind === "chat" ? (
            <>
              <label className="pb-field">
                <span>{t("voice.prefix")}</span>
                <select className="pb-input" value={config.target.prefix} onChange={(e) => changeTarget({ prefix: e.target.value })}>
                  <option value="">{t("voice.prefixNone")}</option>
                  {plugins.map((p) => <option key={p.code} value={`@${p.code}`}>@{p.code}</option>)}
                </select>
              </label>
              <label className="pb-check">
                <input type="checkbox" checked={config.target.submit} onChange={(e) => changeTarget({ submit: e.target.checked })} />
                <span>{t("voice.submit")}</span>
              </label>
            </>
          ) : null}

          {config.target.kind === "tool" && chosen ? (
            <>
              <label className="pb-field">
                <span>{t("voice.tool")}</span>
                <select
                  className="pb-input"
                  value={config.target.tool}
                  onChange={(e) => {
                    const next = chosen.tools.find((x) => x.name === e.target.value);
                    changeTarget({ tool: e.target.value, argument: next?.arguments[0] ?? "" });
                  }}
                >
                  {chosen.tools.map((x) => <option key={x.name} value={x.name} title={x.description}>{x.name}</option>)}
                </select>
              </label>
              <label className="pb-field">
                <span>{t("voice.argument")}</span>
                <select className="pb-input" value={config.target.argument} onChange={(e) => changeTarget({ argument: e.target.value })}>
                  {(tool?.arguments.length ? tool.arguments : ["text"]).map((a) => <option key={a} value={a}>{a}</option>)}
                </select>
              </label>
            </>
          ) : null}
        </div>
        {config.target.kind === "plugin" ? <small>{t("voice.eventHint", { type: "whisper.transcript" })}</small> : null}

        <div className="pb-row">
          <Button size="sm" variant="primary" disabled={saved} onClick={() => void save()}>{t("voice.save")}</Button>
          {saved ? <small>{t("voice.saved")}</small> : null}
        </div>

        {last ? (
          <div className="pb-field">
            <span>{t("voice.last")}</span>
            <blockquote className="pb-quote">{last.text}</blockquote>
            <small>
              {delivery.state === "error"
                ? t("voice.deliveryError", { error: String(delivery.error ?? "") })
                : delivery.state
                  ? t(`voice.delivery.${delivery.state}`)
                  : ""}
            </small>
          </div>
        ) : null}
        <small className="pb-muted">{t("voice.privacy")}</small>
      </div>
    </Panel>
  );
}
