"use client";

import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { Check, RotateCcw } from "lucide-react";
import { useEffect, useId, useRef, useState, type DragEvent } from "react";
import { Button } from "@/components/ui/button";
import { FRAG, fitCanvas, glSetup, within } from "./mercury-shader";

export type MercuryStatus = "idle" | "sending" | "processing" | "done" | "error";

export interface MercuryUploadProps {
  status: MercuryStatus;
  /** Real fraction of bytes transferred, 0 to 1. Only read while sending. */
  progress: number;
  /** What is happening now, in words: "Receiving file", "Validating", … */
  stage: string;
  file: { name: string; size: string } | null;
  accept: string;
  hint: string;
  error?: string | null;
  onFiles: (files: File[]) => void;
  onRetry: () => void;
  onReset: () => void;
}

/**
 * A file control that shows a transfer as mercury pouring into a channel.
 * It is fully controlled: the pool only fills with `progress`, and never invents any.
 * Without a measurable amount (processing) it shows the stage name and no percentage.
 */
export function MercuryUpload({ status, progress, stage, file, accept, hint, error, onFiles, onRetry, onReset }: MercuryUploadProps) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const hintId = useId();
  const percent = Math.floor(Math.min(1, Math.max(0, progress)) * 100);
  const fill = status === "sending" ? progress : status === "processing" || status === "done" ? 1 : 0;

  const choose = (list: FileList | null) => {
    if (list?.length) onFiles(Array.from(list));
  };
  const drop = (event: DragEvent) => {
    event.preventDefault();
    setOver(false);
    if (status === "idle" || status === "error") choose(event.dataTransfer.files);
  };

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
      className={`relative w-full max-w-[460px] overflow-hidden rounded-lg border bg-surface px-6 py-6 ${over ? "border-dashed border-signal" : "border-input"}`}
    >
      <input
        ref={input}
        type="file"
        className="hidden"
        accept={accept}
        data-testid="mercury-input"
        onChange={(event) => {
          choose(event.target.files);
          event.target.value = "";
        }}
      />
      <div className="flex h-[96px] items-start justify-center">
        <AnimatePresence mode="popLayout" initial={false}>
          {file ? (
            <motion.div key="chip" data-mercury-chip initial={{ opacity: 0, y: -14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="relative z-[2] flex max-w-full items-center gap-3 rounded-lg border border-input bg-canvas px-3 py-2">
              <span aria-hidden className="numeric grid h-9 w-9 shrink-0 place-items-center rounded-sm border border-border text-[10px]">
                {file.name.includes(".") ? file.name.split(".").pop()!.slice(0, 4).toUpperCase() : "DIR"}
              </span>
              <span className="min-w-0">
                <span className="block max-w-[260px] truncate font-medium">{file.name}</span>
                <span className="numeric block text-xs text-muted-foreground">{file.size}</span>
              </span>
            </motion.div>
          ) : (
            <motion.div key="pick" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="mt-3">
              <Button variant="outline" aria-describedby={hintId} onClick={() => input.current?.click()}>
                Choose a file, or drop one here
              </Button>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      <Channel status={status} fill={fill} />

      <div className="mt-4 min-h-6 text-center" aria-live="polite">
        {status === "idle" && <p id={hintId} className="text-xs text-muted-foreground">{hint}</p>}
        {(status === "sending" || status === "processing") && (
          <p>
            {stage}
            {status === "sending" && <span className="numeric text-xs"> · {percent}%</span>}
          </p>
        )}
        {status === "done" && (
          <p className="inline-flex items-center gap-1.5 text-success">
            <Check className="size-4" aria-hidden />
            {stage}
          </p>
        )}
      </div>
      {error && <p role="alert" className="mt-1 text-center text-danger">{error}</p>}
      {status === "sending" && <progress className="sr-only" max={100} value={percent} aria-label="Transfer progress" />}
      {status !== "idle" && (
        <div className="mt-3 flex justify-center gap-2">
          {status === "error" && (
            <Button size="sm" onClick={onRetry}>
              <RotateCcw aria-hidden />
              Retry
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={onReset}>
            {status === "sending" || status === "processing" ? "Cancel" : "Choose another file"}
          </Button>
        </div>
      )}
    </div>
  );
}

/** The channel and its WebGL metal. Drops fall only while the pool is behind the real fill. */
function Channel({ status, fill }: { status: MercuryStatus; fill: number }) {
  const reduce = useReducedMotion();
  const wrap = useRef<HTMLDivElement>(null);
  const channel = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [webgl, setWebgl] = useState(true);
  const live = useRef({ status, fill });
  const wake = useRef<() => void>(() => {});

  useEffect(() => {
    live.current = { status, fill };
    wake.current();
  }, [status, fill]);

  useEffect(() => {
    const cv = canvas.current;
    const host = wrap.current;
    if (!cv || !host) return;
    const setup = typeof WebGLRenderingContext === "undefined" ? null : glSetup(cv, FRAG);
    if (!setup) {
      setWebgl(false);
      return;
    }
    const { g, U } = setup;
    const uniform = Object.fromEntries(["uRes", "uOff", "uDpr", "uT", "uFlow", "uPool", "uHang", "uDrop", "uRip"].map((n) => [n, U(n)]));
    let dpr = 1;
    let off: readonly [number, number] = [0, 0];
    const size = () => {
      if (!channel.current) return;
      const area = within(host, channel.current, 12);
      const fitted = fitCanvas(cv, host, { l: area.l, t: 0, r: area.r, b: area.b + 6 });
      dpr = fitted.dpr;
      off = fitted.off;
      g.viewport(0, 0, cv.width, cv.height);
      wake.current();
    };

    const drops: { x: number; y: number; vy: number }[] = [];
    const rips: { x: number; age: number }[] = [];
    let frame = 0;
    let last = 0;
    let time = 1;
    let shown = 0;
    let hang = 0;
    let settledFor = 0;
    const dropData = new Float32Array(24);
    const ripData = new Float32Array(8);

    const draw = (now: number) => {
      const dt = Math.min(1 / 30, last ? (now - last) / 1000 : 1 / 60);
      last = now;
      const { status: state, fill: target } = live.current;
      const box = host.getBoundingClientRect();
      const bar = channel.current!.getBoundingClientRect();
      const cx = bar.left + bar.width / 2 - box.left;
      const cy = bar.top + bar.height / 2 - box.top;
      const halfWidth = bar.width / 2 - 4;
      const radius = bar.height / 2 - 4;
      const top = 0;
      const pouring = state === "sending" && !reduce;

      if (target < shown) shown = target; // reset or retry
      if (pouring && target - shown > 0.005) {
        hang = Math.min(1, hang + dt * 3.4);
        if (hang >= 1 && drops.length < 6) {
          drops.push({ x: cx, y: top + 9, vy: 20 });
          hang = 0.15;
        }
      } else hang = Math.max(0, hang - dt * 3);
      // The pool approaches the real amount and never passes it.
      shown += (target - shown) * Math.min(1, dt * (reduce ? 60 : 5));
      if (target - shown < 0.002) shown = target;

      for (let i = drops.length - 1; i >= 0; i--) {
        const d = drops[i];
        d.vy += 1500 * dt;
        d.y += d.vy * dt;
        if (d.y > cy - radius - 2) {
          drops.splice(i, 1);
          rips.push({ x: d.x, age: 0 });
          if (rips.length > 4) rips.shift();
        }
      }
      for (const r of rips) r.age += dt / 0.9;

      const done = state === "done";
      const half = done || shown <= 0 ? 0 : Math.max(0, shown * halfWidth - radius);
      const poolRadius = done ? radius * 1.8 : shown > 0.001 ? radius : 0;
      if (!reduce) time += dt;

      dropData.fill(0);
      drops.forEach((d, i) => {
        const stretch = Math.min(1.7, 1 + d.vy / 900);
        dropData.set([d.x, d.y, 6 / Math.sqrt(stretch), 6 * stretch], i * 4);
      });
      ripData.fill(-1);
      rips.forEach((r, i) => ripData.set([r.x, r.age], i * 2));
      g.clearColor(0, 0, 0, 0);
      g.clear(g.COLOR_BUFFER_BIT);
      g.uniform2f(uniform.uRes, cv.width, cv.height);
      g.uniform2f(uniform.uOff, off[0], off[1]);
      g.uniform1f(uniform.uDpr, dpr);
      g.uniform1f(uniform.uT, time);
      g.uniform1f(uniform.uFlow, pouring || state === "processing" ? 0.5 : 0);
      g.uniform4f(uniform.uPool, cx, cy, half, poolRadius);
      g.uniform3f(uniform.uHang, cx, top + 1 + hang * 4.5, pouring ? 2 + hang * 4.5 : 0);
      g.uniform4fv(uniform.uDrop, dropData);
      g.uniform2fv(uniform.uRip, ripData);
      g.drawArrays(g.TRIANGLE_STRIP, 0, 4);

      // Stop the loop once nothing is moving.
      const moving = state === "sending" || state === "processing" || drops.length > 0 || shown !== target;
      settledFor = moving ? 0 : settledFor + dt;
      frame = settledFor < 1 && !(reduce && !moving) ? requestAnimationFrame(draw) : 0;
    };
    wake.current = () => {
      settledFor = 0;
      if (!frame) {
        last = 0;
        frame = requestAnimationFrame(draw);
      }
    };

    const lost = (event: Event) => {
      event.preventDefault();
      setWebgl(false);
    };
    cv.addEventListener("webglcontextlost", lost);
    const observer = new ResizeObserver(size);
    observer.observe(host);
    size();
    return () => {
      cancelAnimationFrame(frame);
      wake.current = () => {};
      observer.disconnect();
      cv.removeEventListener("webglcontextlost", lost);
    };
  }, [reduce]);

  return (
    <div ref={wrap} className="relative -mt-2 pt-6">
      <div ref={channel} className="relative mx-auto h-[26px] w-full max-w-[320px] rounded-full bg-[#1c2227] shadow-[inset_0_2px_5px_rgba(0,0,0,.8)]">
        {!webgl && (
          <div data-testid="mercury-fallback" aria-hidden className="absolute inset-y-[4px] left-1/2 -translate-x-1/2 rounded-full bg-gradient-to-b from-[#f2f3f8] via-[#9a9eb0] to-[#5b5e6b] transition-[width]" style={{ width: `${fill * 100}%` }} />
        )}
      </div>
      <canvas ref={canvas} aria-hidden className="pointer-events-none absolute z-[1]" style={{ display: webgl ? "block" : "none" }} />
    </div>
  );
}
