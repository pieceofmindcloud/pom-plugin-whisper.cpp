/**
 * The listening loop. While idle it keeps the last seconds of audio and,
 * whenever someone speaks, transcribes a short window and looks for the wake
 * word. Once heard it records the command until a silence (or the time limit),
 * transcribes it and hands the text over. One transcription at a time: a
 * window that arrives while one runs waits for the next.
 */
import { concat, encodeWav, loudness, openMicrophone, SAMPLE_RATE, type Microphone } from "./audio";
import { findWakeWord } from "./wake";
import type { Transcript } from "../host/runtime";

export type VoiceSettings = {
  wake_words: string[];
  variants: string[];
  model: string;
  language: string;
  silence_ms: number;
  max_seconds: number;
  sensitivity: number;
};

export type VoiceState = "off" | "listening" | "heard" | "recording" | "transcribing" | "error";

export type Command = { text: string; wake_word: string; language: string; duration: number; at: string };

type Transcribe = (file: Blob, model: string, language: string) => Promise<Transcript>;

/** Seconds of audio the wake window holds. */
const WINDOW_S = 2.5;
/** How often a window is checked while someone speaks. */
const CHECK_EVERY_S = 1;

export class VoiceListener {
  private mic: Microphone | null = null;
  private ring: Float32Array[] = [];
  private command: Float32Array[] = [];
  private state: VoiceState = "off";
  private busy = false;
  private sinceCheck = 0;
  private spokeSinceCheck = false;
  private quietFor = 0;
  private recordedFor = 0;
  private heardWord = "";
  private prefix = "";

  constructor(
    private settings: VoiceSettings,
    private transcribe: Transcribe,
    private onState: (state: VoiceState, detail?: string) => void,
    private onCommand: (command: Command) => void,
  ) {}

  update(settings: VoiceSettings) {
    this.settings = settings;
  }

  /** Loudness above which a frame counts as speech; higher sensitivity, lower bar. */
  private get threshold(): number {
    return 0.03 - this.settings.sensitivity * 0.022;
  }

  async start() {
    if (this.mic) return;
    this.mic = await openMicrophone();
    this.mic.onFrame((frame) => this.frame(frame));
    this.set("listening");
  }

  stop() {
    this.mic?.stop();
    this.mic = null;
    this.ring = [];
    this.command = [];
    this.set("off");
  }

  private set(state: VoiceState, detail?: string) {
    this.state = state;
    this.onState(state, detail);
  }

  private frame(frame: Float32Array) {
    const seconds = frame.length / SAMPLE_RATE;
    const speaking = loudness(frame) > this.threshold;
    if (this.state === "recording" || this.state === "heard") {
      this.command.push(frame);
      this.recordedFor += seconds;
      this.quietFor = speaking ? 0 : this.quietFor + seconds;
      const silent = this.quietFor * 1000 >= this.settings.silence_ms && this.recordedFor > 0.6;
      if (speaking && this.state === "heard") this.set("recording");
      if (silent || this.recordedFor >= this.settings.max_seconds) void this.finishCommand();
      return;
    }
    if (this.state !== "listening") return;
    this.ring.push(frame);
    let held = this.ring.reduce((n, f) => n + f.length, 0) / SAMPLE_RATE;
    while (held > WINDOW_S && this.ring.length > 1) {
      held -= this.ring.shift()!.length / SAMPLE_RATE;
    }
    this.sinceCheck += seconds;
    this.spokeSinceCheck ||= speaking;
    if (this.sinceCheck >= CHECK_EVERY_S && this.spokeSinceCheck && !this.busy) {
      this.sinceCheck = 0;
      this.spokeSinceCheck = false;
      void this.checkWindow(concat(this.ring));
    } else if (this.sinceCheck >= CHECK_EVERY_S) {
      this.sinceCheck = 0;
      this.spokeSinceCheck = false;
    }
  }

  private async checkWindow(samples: Float32Array) {
    const { wake_words, variants, model, language, sensitivity } = this.settings;
    if (!model || wake_words.length === 0) return;
    this.busy = true;
    try {
      const heard = await this.transcribe(encodeWav(samples), model, language);
      if (this.state !== "listening") return;
      const match = findWakeWord(heard.text, wake_words, variants, sensitivity);
      if (match) {
        this.heardWord = match.word;
        this.prefix = match.rest;
        this.command = [];
        this.recordedFor = 0;
        this.quietFor = 0;
        this.ring = [];
        this.set("heard", match.word);
      }
    } catch (error) {
      this.set("error", error instanceof Error ? error.message : String(error));
      window.setTimeout(() => this.mic && this.state === "error" && this.set("listening"), 3000);
    } finally {
      this.busy = false;
    }
  }

  private async finishCommand() {
    const samples = concat(this.command);
    this.command = [];
    this.set("transcribing");
    const { model, language } = this.settings;
    try {
      const heard = await this.transcribe(encodeWav(samples), model, language);
      // what followed the wake word in its own window, then the recording
      const text = [this.prefix, heard.text.trim()].filter(Boolean).join(" ");
      if (text) {
        this.onCommand({
          text,
          wake_word: this.heardWord,
          language: heard.language,
          duration: heard.duration,
          at: new Date().toISOString(),
        });
      }
      if (this.mic) this.set("listening");
    } catch (error) {
      this.set("error", error instanceof Error ? error.message : String(error));
      window.setTimeout(() => this.mic && this.state === "error" && this.set("listening"), 3000);
    }
  }
}

/** One take of the enrollment: records until a silence after speech, at most `max_s`. */
export async function recordTake(sensitivity: number, max_s = 4): Promise<Float32Array> {
  const mic = await openMicrophone();
  const frames: Float32Array[] = [];
  const threshold = 0.03 - sensitivity * 0.022;
  return new Promise((resolve) => {
    let spoke = false;
    let quiet = 0;
    let total = 0;
    mic.onFrame((frame) => {
      const seconds = frame.length / SAMPLE_RATE;
      frames.push(frame);
      total += seconds;
      const loud = loudness(frame) > threshold;
      spoke ||= loud;
      quiet = loud ? 0 : quiet + seconds;
      if ((spoke && quiet > 0.7) || total >= max_s) {
        mic.stop();
        resolve(concat(frames));
      }
    });
  });
}
