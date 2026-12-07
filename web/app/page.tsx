"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";
import { PlanGraph } from "@/components/PlanGraph";
import { AnswerPanel, NodeInspector, Timing, TurnList } from "@/components/Panels";
import { ComparisonCard, DemoPanel, EventList, type DemoEvent } from "@/components/Demo";
import { api, type Comparison, type DemoState, type PlanView, type TurnView } from "@/lib/api";

export default function TracePage() {
  const [principal, setPrincipal] = useState("alice");
  const [scope, setScope] = useState("demo");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [turns, setTurns] = useState<TurnView[]>([]);
  const [version, setVersion] = useState<number | null>(null);
  const [plan, setPlan] = useState<PlanView | null>(null);
  const [nodeId, setNodeId] = useState<string | null>(null);
  const [citation, setCitation] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [demo, setDemo] = useState<DemoState | null>(null);
  const [comparisons, setComparisons] = useState<Comparison[]>([]);
  const [events, setEvents] = useState<DemoEvent[]>([]);

  // Demo mode: the SEC demo server answers /demo/state; the plain API server does not.
  useEffect(() => {
    api
      .demoState("analyst")
      .then((s) => {
        setDemo(s);
        setPrincipal("analyst");
        setScope(s.scope);
      })
      .catch(() => {});
  }, []);

  async function refreshComparisons(sid: string) {
    if (!demo) return;
    try {
      setComparisons(await api.comparisons(principal, sid));
    } catch {
      /* display only */
    }
  }

  async function admin(action: () => Promise<DemoState>, text: string) {
    const s = await run(action);
    if (!s) return;
    setDemo(s);
    setEvents((prev) => [...prev, { beforeVersion: turns.length + 1, text }]);
  }

  function resetSession() {
    setSessionId(null);
    setTurns([]);
    setVersion(null);
    setPlan(null);
    setComparisons([]);
    setEvents([]);
    setError(null);
  }

  const turn = turns.find((t) => t.version === version) ?? null;
  const node = plan?.nodes.find((n) => n.id === nodeId) ?? null;
  const highlighted = useMemo(
    () =>
      new Set(
        citation && plan
          ? plan.nodes.filter((n) => n.evidence.some((e) => e.evidence_id === citation)).map((n) => n.id)
          : [],
      ),
    [citation, plan],
  );

  async function run<T>(fn: () => Promise<T>): Promise<T | undefined> {
    setBusy(true);
    setError(null);
    try {
      return await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function select(v: number, sid = sessionId) {
    if (!sid) return;
    setVersion(v);
    setNodeId(null);
    setCitation(null);
    const p = await run(() => api.plan(principal, sid, v));
    if (p) setPlan(p);
  }

  async function startSession(e: FormEvent) {
    e.preventDefault();
    const s = await run(() => api.createSession(principal, scope));
    if (!s) return;
    setSessionId(s.session_id);
    setTurns([]);
    setVersion(null);
    setPlan(null);
  }

  async function ask(e: FormEvent) {
    e.preventDefault();
    // One request at a time from this page (Enter must not bypass the disabled button).
    if (busy || !sessionId || !text.trim()) return;
    const question = text.trim();
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const t = await api.ask(principal, sessionId, question, turns.length);
      setText("");
      setTurns((prev) => [...prev, t]);
      await refreshComparisons(sessionId);
      setBusy(false);
      await select(t.version, sessionId);
      return;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes('"superseded"')) setNotice("A newer question superseded this one; it was not committed.");
      else setError(msg);
    }
    // The server is the source of truth: after any failure, resync committed turns.
    try {
      const tr = await api.trace(principal, sessionId);
      setTurns(tr.turns);
      if (tr.turns.length && tr.version !== turns.length) await select(tr.version, sessionId);
    } catch {
      /* keep the original error visible */
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="shell">
      <aside className="sidebar">
        <h1>{demo ? "DeltaQuery: SEC filings demo" : "DeltaQuery trace"}</h1>
        <form onSubmit={startSession} className="stack">
          {demo ? (
            <div className="stack">
              <span className="field-label">Signed in as</span>
              <div className="seg" role="group" aria-label="User">
                {Object.entries(demo.principals)
                  .filter(([p]) => p !== "admin")
                  .map(([p, desc]) => (
                    <button
                      key={p}
                      type="button"
                      title={desc}
                      className={`seg-btn ${principal === p ? "seg-on" : ""}`}
                      aria-pressed={principal === p}
                      disabled={!!sessionId}
                      onClick={() => setPrincipal(p)}
                    >
                      {p}
                    </button>
                  ))}
              </div>
              <span className="muted small">{demo.principals[principal]}</span>
            </div>
          ) : (
            <label>
              Principal <span className="muted small">(dev only, sent as X-Principal)</span>
              <input value={principal} onChange={(e) => setPrincipal(e.target.value)} disabled={!!sessionId} />
            </label>
          )}
          <label>
            Scope
            <input value={scope} onChange={(e) => setScope(e.target.value)} disabled={!!sessionId} />
          </label>
          {!sessionId ? (
            <button type="submit" disabled={busy}>
              Start session
            </button>
          ) : (
            <p className="muted small mono">
              session {sessionId}{" "}
              <button type="button" className="link-btn" onClick={resetSession}>
                New session
              </button>
            </p>
          )}
        </form>

        {sessionId && (
          <form onSubmit={ask} className="stack">
            <label>
              {turns.length ? "Revise the question" : "Ask a question"}
              <textarea
                rows={3}
                value={text}
                readOnly={busy}
                aria-busy={busy}
                placeholder={
                  demo
                    ? demo.examples[Math.min(turns.length, 1)]
                    : turns.length
                      ? "e.g. Replace Azure with GCP"
                      : "e.g. Compare AWS and Azure DR"
                }
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) ask(e);
                }}
              />
            </label>
            <button type="submit" disabled={busy || !text.trim()}>
              {busy ? "Working…" : "Send"}
            </button>
            {demo && (
              <div className="chips">
                {demo.examples.map((ex) => (
                  <button key={ex} type="button" className="chip chip-example" onClick={() => setText(ex)}>
                    {ex}
                  </button>
                ))}
              </div>
            )}
          </form>
        )}
        {demo && (
          <DemoPanel
            state={demo}
            busy={busy}
            onSnapshot={(k) =>
              k !== demo.snapshot && admin(() => api.setSnapshot(k), `Switched to the ${demo.snapshot_labels[String(k)]}`)
            }
            onToggleSource={(id, revoked) => {
              const co = demo.companies.find((c) => c.sources.some((x) => x.source_id === id));
              const name = co?.sources.find((x) => x.source_id === id)?.name ?? id;
              return revoked
                ? admin(() => api.restore(id), `Restored ${co?.name} ${name}`)
                : admin(() => api.revoke(id), `Revoked ${co?.name} ${name}`);
            }}
          />
        )}
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        {notice && (
          <p className="notice" role="status">
            {notice}
          </p>
        )}
        <h2>Turns</h2>
        <TurnList turns={turns} selected={version} onSelect={(v) => select(v)} />
      </aside>

      <section className="main">
        {turn && plan ? (
          <>
            <header className="main-head">
              <div>
                <h2>
                  v{turn.version}: {turn.text}
                </h2>
                <p className="muted small">
                  {turn.intent.task} · {turn.intent.entities.join(", ")} · {turn.intent.dimensions.join(", ")}
                  {turn.intent.constraints.map((c) => ` · ${c.attribute} ${c.op} ${c.value_seconds}s`).join("")}
                </p>
              </div>
              <Timing turn={turn} />
            </header>
            <EventList events={events} version={turn.version} />
            {demo && (
              <ComparisonCard
                c={comparisons.find((c) => c.version === turn.version)}
                all={comparisons.filter((c) => c.version <= turn.version)}
              />
            )}
            <div className="legend">
              <span className="chip chip-executed">executed</span>
              <span className="chip chip-reused">reused</span>
              <span className="chip chip-skipped">skipped: evidence sufficient</span>
              {plan.removed.length > 0 && (
                <span className="chip chip-removed">removed since v{turn.version - 1}</span>
              )}
              <span className="muted small">Click a node for its evidence; click a citation to find its source nodes.</span>
            </div>
            <PlanGraph plan={plan} selected={nodeId} highlighted={highlighted} onSelect={setNodeId} />
            <div className="bottom">
              <section className="card">
                <h3>Answer</h3>
                <AnswerPanel answer={turn.answer} active={citation} onCite={setCitation} />
              </section>
              <section className="card">
                <NodeInspector node={node} />
              </section>
            </div>
          </>
        ) : (
          <div className="empty">
            {demo ? (
              <p>
                Ask about {demo.companies.map((c) => c.name).join(", ")} ({demo.metrics.join(", ").replaceAll("_", " ")}).
                Then revise the question, revoke a section or switch to the newer filing, and watch which search steps
                rerun.
              </p>
            ) : (
              <p>Start a session and ask a question. Each revision shows which plan nodes were reused, executed, or removed.</p>
            )}
          </div>
        )}
      </section>
    </main>
  );
}
