"use client";

import { useState } from "react";
import type { Comparison, DemoState } from "@/lib/api";

export interface DemoEvent {
  beforeVersion: number; // happened before this turn number
  text: string;
}

// Admin controls: filing year and section access. Actions run as the `admin` principal.
export function DemoPanel({
  state,
  busy,
  onSnapshot,
  onToggleSource,
}: {
  state: DemoState;
  busy: boolean;
  onSnapshot: (k: number) => void;
  onToggleSource: (sourceId: string, revoked: boolean) => void;
}) {
  const [company, setCompany] = useState(state.companies[0]?.id ?? "");
  const c = state.companies.find((x) => x.id === company) ?? state.companies[0];
  const revoked = state.companies.flatMap((x) =>
    x.sources.filter((s) => s.revoked).map((s) => ({ company: x.name, ...s })),
  );
  return (
    <section className="demo-panel">
      <h2>Admin actions</h2>
      <div className="seg" role="group" aria-label="Filing year">
        {Object.entries(state.snapshot_labels).map(([k, label]) => (
          <button
            key={k}
            className={`seg-btn ${state.snapshot === Number(k) ? "seg-on" : ""}`}
            aria-pressed={state.snapshot === Number(k)}
            disabled={busy}
            onClick={() => onSnapshot(Number(k))}
          >
            {label}
          </button>
        ))}
      </div>
      <p className="muted small">
        Filings in use:{" "}
        {state.companies.map((x) => `${x.name} FY${x.fiscal_years[String(state.snapshot)] ?? "?"}`).join(", ")}
      </p>

      <label>
        Section access
        <select value={c?.id} onChange={(e) => setCompany(e.target.value)}>
          {state.companies.map((x) => (
            <option key={x.id} value={x.id}>
              {x.name}
            </option>
          ))}
        </select>
      </label>
      {c && (
        <ul className="sections">
          {c.sources.map((s) => (
            <li key={s.source_id} className={s.revoked ? "sec-revoked" : ""}>
              <span title={s.source_id}>{s.name}</span>
              <button className="link-btn" disabled={busy} onClick={() => onToggleSource(s.source_id, s.revoked)}>
                {s.revoked ? "Restore" : "Revoke"}
              </button>
            </li>
          ))}
        </ul>
      )}
      {revoked.length > 0 && (
        <p className="small">
          <strong>Revoked:</strong> {revoked.map((r) => `${r.company} ${r.name.split(".")[0]}`).join(", ")}
        </p>
      )}
    </section>
  );
}

export function ComparisonCard({ c, all }: { c: Comparison | undefined; all: Comparison[] }) {
  if (!c) return null;
  const total = (k: keyof Comparison) => all.reduce((n, x) => n + (x[k] as number), 0);
  const full = total("searches_full");
  const dq = total("searches_deltaquery");
  const rows: [string, number, string][] = [
    ["Search everything again", c.searches_full, ""],
    [
      "Exact cache, ignores permissions",
      c.searches_exact_cache,
      c.exact_cache_revoked_sources.length
        ? `would cite revoked text (${c.exact_cache_revoked_passages} passages)`
        : c.exact_cache_same_output
          ? ""
          : "different evidence",
    ],
    ["DeltaQuery", c.searches_deltaquery, "same evidence as a fresh search"],
  ];
  const max = Math.max(1, ...rows.map((r) => r[1]));
  return (
    <section className="card compare" aria-label="Searches this turn">
      <div className="compare-head">
        <h3>Searches this turn</h3>
        <span className="muted small">
          Session so far: {dq} of {full} searches run ({full ? Math.round((100 * (full - dq)) / full) : 0}% saved)
        </span>
      </div>
      <table className="bars">
        <tbody>
          {rows.map(([name, v, note]) => {
            const bad = note.startsWith("would cite");
            return (
              <tr key={name} className={name === "DeltaQuery" ? "bar-dq" : bad ? "bar-bad" : ""}>
                <th scope="row">{name}</th>
                <td className="bar-cell">
                  <span className="bar" style={{ width: `${(100 * v) / max}%` }} />
                  <span className="bar-v">{v}</span>
                </td>
                <td className="bar-note">{note}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {c.exact_cache_revoked_sources.length > 0 && (
        <p className="warn small">
          A cache that ignores permissions would have answered from{" "}
          {c.exact_cache_revoked_sources.map((s) => (
            <code key={s}>{s}</code>
          ))}
          , which this user may no longer read. DeltaQuery reran only the affected steps.
        </p>
      )}
    </section>
  );
}

export function EventList({ events, version }: { events: DemoEvent[]; version: number }) {
  const shown = events.filter((e) => e.beforeVersion === version);
  if (!shown.length) return null;
  return (
    <ul className="events">
      {shown.map((e, i) => (
        <li key={i}>{e.text}</li>
      ))}
    </ul>
  );
}
