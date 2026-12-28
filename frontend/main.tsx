import React, { useEffect, useState as state } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
const labels = "Airplane Car Bird Cat Deer Dog Frog Horse Ship Truck".split(
  " ",
);
const pct = (v: number) => (100 * v).toFixed(1) + "%",
  best = (p: number[]) => p.indexOf(Math.max(...p));
const models = { res20: "ResNet-20", vgg: "VGG-11 BN" };
const tabs = [
  "Attribution studio",
  "Convolution",
  "Experiments",
  "Error analysis",
];
function Heat({
  src,
  map,
  opacity = 90,
}: {
  src: string;
  map: number[][];
  opacity?: number;
}) {
  return (
    <div className="picture">
      <img src={src} />
      <canvas
        style={{ opacity: opacity / 100 }}
        width="32"
        height="32"
        ref={(el) => {
          if (!el) return;
          let ctx = el.getContext("2d")!;
          ctx.clearRect(0, 0, 32, 32);
          map.flat().forEach((v, i) => {
            const stops = [
              [17, 13, 90],
              [50, 50, 208],
              [155, 29, 166],
              [250, 72, 45],
              [255, 205, 43],
              [255, 255, 198],
            ];
            const n = Math.min(4, Math.floor(v * 5)),
              f = v * 5 - n;
            const rgb = stops[n].map((x, k) =>
              Math.round(x + (stops[n + 1][k] - x) * f),
            );
            ctx.fillStyle =
              "rgba(" + rgb.join(",") + "," + (0.38 + 0.56 * v) + ")";
            ctx.fillRect(i % 32, i >> 5, 1, 1);
          });
        }}
      />
    </div>
  );
}
async function inspect(key: string, id: number, file?: File, target = -1) {
  let body = new FormData();
  if (file) body.append("file", file);
  let r = await fetch("/inspect/" + key + "/" + id + "?target=" + target, {
    method: "POST",
    body,
  });
  if (!r.ok) throw Error("Unable to analyze image. Try a smaller PNG or JPEG.");
  return r.json();
}
function Inspector({ d, choose }: any) {
  let [layer, L] = state(0),
    [ch, C] = state(0),
    [pos, P] = state(24);
  let a = d.layers[layer],
    t = d.target,
    q = d.occ[pos],
    change = d.p[t] - q[t];
  let [opacity, O] = state(80),
    [method, M] = state("Grad-CAM");
  let drops = d.occ.map((p: number[]) => d.p[t] - p[t]);
  return (
    <>
      <div className="bench">
        <div>
          <small>
            Input <span>32 × 32</span>
          </small>
          <img src={d.image} />
          <footer>
            {d.truth == null
              ? "Custom image"
              : "True label · " + labels[d.truth]}
          </footer>
        </div>
        <div>
          <small>
            <select
              aria-label="Method"
              value={method}
              onChange={(e) => M(e.target.value)}
            >
              {["Grad-CAM", "Integrated gradients", "Saliency"].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </small>
          <Heat
            src={d.image}
            opacity={opacity}
            map={
              method === "Grad-CAM"
                ? (Object.values(d.cam).at(-1) as number[][])
                : method === "Saliency"
                  ? d.sal
                  : d.ig
            }
          />
          <footer>
            Low <b className="ramp" /> High
          </footer>
        </div>
        <div>
          <small>
            Occlusion <span>8 × 8</span>
          </small>
          <div
            className="picture"
            onPointerMove={(e) => {
              let r = e.currentTarget.getBoundingClientRect(),
                idx = (x: number) =>
                  Math.max(0, Math.min(6, Math.round((x / r.width) * 8 - 1)));
              P(idx(e.clientX - r.left) + idx(e.clientY - r.top) * 7);
            }}
          >
            <img src={d.image} />
            <i
              style={{
                left: (pos % 7) * 12.5 + "%",
                top: Math.floor(pos / 7) * 12.5 + "%",
              }}
            />
          </div>
          <footer>
            Move mask
            <input
              aria-label="Window position"
              type="range"
              max="48"
              value={pos}
              onChange={(e) => P(+e.target.value)}
            />
          </footer>
        </div>
        <aside>
          <small>
            Prediction <span>Top 5</span>
          </small>
          <div className="winner">
            {labels[best(d.p)]}
            <b>{pct(Math.max(...d.p))}</b>
          </div>
          {labels
            .map((_, i) => i)
            .sort((i, j) => d.p[j] - d.p[i])
            .slice(0, 5)
            .map((i) => (
              <button
                className="score"
                title="Explain this class"
                key={i}
                onClick={() => choose(i)}
              >
                {labels[i]}
                <b>{pct(d.p[i])}</b>
                <div>
                  <div style={{ width: pct(d.p[i]) }} />
                </div>
              </button>
            ))}
          <footer className="delta">
            {labels[t]} after mask{" "}
            <strong>
              {pct(q[t])} ({change <= 0 ? "+" : ""}
              {(-change * 100).toFixed(1)} pp)
            </strong>
          </footer>
        </aside>
      </div>
      <div className="tools">
        Explain
        <select
          aria-label="Target class"
          value={t}
          onChange={(e) => choose(+e.target.value)}
        >
          {labels.map((l, i) => (
            <option key={l} value={i}>
              {l}
            </option>
          ))}
        </select>
        Overlay
        <input
          type="range"
          aria-label="Overlay opacity"
          value={opacity}
          onChange={(e) => O(+e.target.value)}
        />
        {opacity}%
        <span>
          Masked prediction　
          <b>
            {labels[best(q)]} {pct(Math.max(...q))}
          </b>
        </span>
      </div>
      {method !== "Grad-CAM" && (
        <p>
          {method === "Saliency"
            ? "Maximum absolute input gradient across RGB channels."
            : "Integrated gradients of the class logit from mean RGB, using 32 trapezoidal steps. Absolute contributions summed across RGB."}
        </p>
      )}
      <article>
        <h2>Layer comparison</h2>
        <p>
          Grad-CAM for {labels[t]} across three stages, alongside the measured
          effect of each mask.
        </p>
        <div className="four">
          {Object.keys(d.cam).map((k) => (
            <div key={k}>
              <Heat src={d.image} map={d.cam[k]} />
              {k} · {d.layers.find((l: any) => l.name === k).size}²
            </div>
          ))}
          <div>
            <div className="tiles">
              {drops.map((v: number, i: number) => (
                <button
                  key={i}
                  aria-label={"Window " + i}
                  title={pct(v)}
                  onMouseEnter={() => P(i)}
                  onClick={() => P(i)}
                  style={{
                    background:
                      v >= 0
                        ? "rgba(240,79,30," + v + ")"
                        : "rgba(39,85,240," + -v + ")",
                    outline: i === pos ? "2px solid black" : "",
                  }}
                />
              ))}
            </div>
            Confidence drop · {(change * 100).toFixed(1)} pp
          </div>
        </div>
        <p>
          Grad-CAM runs from indigo to yellow, scaled per layer. The 7 × 7 grid
          shows signed probability drops for 8 × 8 windows at stride 4. Orange
          indicates a drop, blue a gain. Hover to inspect.
        </p>
      </article>
      <article>
        <h2>Feature maps</h2>
        <select
          value={layer}
          onChange={(e) => {
            L(+e.target.value);
            C(0);
          }}
        >
          {d.layers.map((l: any, i: number) => (
            <option key={i} value={i}>
              {l.name} · {l.count} × {l.size}²
            </option>
          ))}
        </select>
        <h3>
          Channel {ch} / {a.count - 1}
        </h3>
        <input
          aria-label="Channel"
          type="range"
          max={a.count - 1}
          value={ch}
          onChange={(e) => C(+e.target.value)}
        />
        <div className="maps">
          {[
            ch,
            ...Array.from(
              { length: Math.min(15, a.count - 1) },
              (_, i) => (ch + i + 1) % a.count,
            ),
          ].map((j) => (
            <button
              key={j}
              onClick={() => C(j)}
              style={{
                backgroundImage: "url(" + a.src + ")",
                backgroundSize: "100% " + 100 * a.count + "%",
                backgroundPosition: "0 " + (100 * j) / (a.count - 1) + "%",
              }}
            >
              {j}
            </button>
          ))}
        </div>
        <p>
          Each channel uses its own minimum and maximum. Flat channels appear
          black.
        </p>
      </article>
    </>
  );
}
function Conv({ d }: any) {
  let [pos, P] = state(300),
    [play, S] = state(false),
    [c, C] = state(0);
  useEffect(() => {
    if (play) {
      let id = setInterval(() => P((v) => (v + 1) % 900), 150);
      return () => clearInterval(id);
    }
  }, [play]);
  let x = pos % 30,
    y = Math.floor(pos / 30);
  let patch = (j: number) =>
    d.x[j].slice(y, y + 3).flatMap((row: number[]) => row.slice(x, x + 3));
  let terms = (j: number) =>
    patch(j).map((v: number, i: number) => v * d.w[j].flat()[i]);
  let total = [0, 1, 2].flatMap(terms).reduce((a, b) => a + b, d.bias);
  let matrix = (arr: number[]) => (
    <div className="matrix">
      {arr.map((v, i) => (
        <code key={i}>{v.toFixed(3)}</code>
      ))}
    </div>
  );
  let pool = d.x[c].slice(y, y + 2).flatMap((r: number[]) => r.slice(x, x + 2));
  return (
    <article>
      <small>First convolution / Filter 0 · interior positions</small>
      <div className="split">
        <div>
          <div className="picture">
            <img src={d.image} />
            <i
              style={{
                width: "9.375%",
                height: "9.375%",
                top: y * 3.125 + "%",
                left: x * 3.125 + "%",
                background: "transparent",
              }}
            />
          </div>
          <input
            aria-label="Kernel position"
            type="range"
            value={pos}
            max="899"
            onChange={(e) => P(+e.target.value)}
          />
          <button onClick={() => S(!play)}>{play ? "Pause" : "▶ Play"}</button>{" "}
          ({x + 1}, {y + 1})
        </div>
        <div>
          {["Red", "Green", "Blue"].map((s, i) => (
            <button
              key={s}
              className={c === i ? "on" : ""}
              onClick={() => C(i)}
            >
              {s}
            </button>
          ))}
          <h3>Normalized input × learned kernel</h3>
          {matrix(patch(c))} × {matrix(d.w[c].flat())}
          <h3>Element products</h3>
          {matrix(terms(c))}
          <p>
            Sum over RGB + bias ({d.bias.toFixed(3)}) ={" "}
            <b>{total.toFixed(4)}</b>
          </p>
          <h3>Operator examples</h3>ReLU({total.toFixed(3)}) ={" "}
          {Math.max(0, total).toFixed(3)}
          <p>2 × 2 max pooling over the input corner</p>max(
          {pool.map((v: number) => v.toFixed(2)).join(", ")}) ={" "}
          {Math.max(...pool).toFixed(2)}
          <p>
            These examples isolate each operation. Both models apply batch
            normalization before the first ReLU.
          </p>
        </div>
      </div>
    </article>
  );
}
function Study({ results }: any) {
  let [shift, S] = state(true),
    [acc, A] = state(false);
  return (
    <>
      <article>
        <h2>Does masking highlighted regions change the prediction?</h2>
        <p>
          1,000 shared CIFAR-10 test images · fixed original prediction · mean
          RGB fill · 2,000 paired bootstrap samples
        </p>
        <button className={shift ? "on" : ""} onClick={() => S(true)}>
          Shifted mask
        </button>
        <button className={!shift ? "on" : ""} onClick={() => S(false)}>
          Random pixels
        </button>
        　
        <select value={+acc} onChange={() => A(!acc)}>
          <option value="0">Confidence</option>
          <option value="1">Accuracy</option>
        </select>
      </article>
      <div className="pair">
        {Object.entries(models).map(([key, name]) => {
          let a =
            results[key][
              shift
                ? acc
                  ? "shiftAcc"
                  : "shiftConf"
                : acc
                  ? "accuracy"
                  : "confidence"
            ];
          return (
            <article key={key}>
              <small>
                {name} · {key === "vgg" ? "2 × 2" : "8 × 8"} CAM
              </small>
              <h2>Δ AUC {a.delta[0].toFixed(3)}</h2>95% CI [
              {a.delta
                .slice(1)
                .map((v: number) => v.toFixed(3))
                .join(", ")}
              ]
              <svg viewBox="0 0 360 210">
                {[0, 25, 50, 75, 100].map((j) => (
                  <g key={j}>
                    <text x="0" y={185 - j * 1.65}>
                      {j}%
                    </text>
                    <path
                      stroke="#ddd"
                      d={"M36 " + (181 - j * 1.65) + "h310"}
                    />
                  </g>
                ))}
                {["cam", "random"].map((k, i) => (
                  <polyline
                    key={k}
                    fill="none"
                    stroke={i ? "#294bcc" : "#df552a"}
                    strokeWidth="3"
                    points={a[k]
                      .map(
                        (v: number, j: number) =>
                          39 + j * 60 + "," + (181 - v * 165),
                      )
                      .join(" ")}
                  />
                ))}
                {a.cam.map((_: number, j: number) => (
                  <text key={j} x={32 + j * 60} y="204">
                    {j * 10}%
                  </text>
                ))}
              </svg>
              <b style={{ color: "#df552a" }}>
                ● Grad-CAM {a.auc[0].toFixed(3)}
              </b>
              　
              <b style={{ color: "#294bcc" }}>
                　 ● Control {a.auc[1].toFixed(3)}
              </b>
              <table>
                <thead>
                  <tr>
                    <th>Masked</th>
                    <th>CAM Δ pp</th>
                    <th>Ctrl Δ pp</th>
                    <th>Gap [95% CI] · pp</th>
                  </tr>
                </thead>
                <tbody>
                  {a.gap.slice(1).map((g: number[], j: number) => (
                    <tr key={j}>
                      <td>{10 * j + 10}%</td>
                      <td>{((a.cam[0] - a.cam[j + 1]) * 100).toFixed(1)}</td>
                      <td>
                        {((a.random[0] - a.random[j + 1]) * 100).toFixed(1)}
                      </td>
                      <td>{g.map((v) => (100 * v).toFixed(1)).join(" / ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </article>
          );
        })}
      </div>
      <article>
        Positive Δ AUC means a larger effect from deleting salient pixels. We
        integrate the remaining score from 0 to 50% masked. Random pixels
        disrupt local texture. Shifting the mask preserves its shape modulo
        wraparound. VGG’s coarse spatial map limits localization.
      </article>
    </>
  );
}
function Errors({ r, k, pick }: any) {
  let [filter, F] = state(-1),
    [cams, U] = state<any[]>([]);
  let wrong = r.cases.filter(
    ([id, y, p]: number[]) => y !== p && (filter < 0 || y === filter),
  );
  let bad = wrong[0],
    good = r.cases.find(([, y, p]: number[]) => y === p && y === bad?.[1]);
  useEffect(() => {
    let active = true;
    U([]);
    if (bad && good)
      Promise.all([good, bad].map((row) => inspect(k, row[0])))
        .then((v) => {
          if (active) U(v);
        })
        .catch(() => {});
    return () => {
      active = false;
    };
  }, [k, filter]);
  return (
    <>
      <div className="pair">
        <article>
          <small>True ↓ / Predicted →</small>
          <table>
            <thead>
              <tr>
                <th>Class</th>
                {labels.map((s, i) => (
                  <th key={i} title={s}>
                    {i}
                  </th>
                ))}
                <th>Acc.</th>
              </tr>
            </thead>
            <tbody>
              {r.matrix.map((row: number[], i: number) => (
                <tr key={i}>
                  <td>
                    {i} {labels[i]}
                  </td>
                  {row.map((n, j) => (
                    <td
                      key={j}
                      style={{
                        background:
                          i === j
                            ? "#b5e7d5"
                            : "rgba(255,95,40," + Math.min(0.9, n / 10) + ")",
                      }}
                    >
                      {n || "·"}
                    </td>
                  ))}
                  <td>{pct(row[i] / row.reduce((a, b) => a + b))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </article>
        <article>
          <small>Correct vs. incorrect · final Grad-CAM</small>
          <div className="pair">
            {cams.map((d, i) => (
              <div key={i}>
                <Heat
                  src={d.image}
                  map={Object.values(d.cam).at(-1) as number[][]}
                />
                {labels[d.truth]} → {labels[best(d.p)]}
              </div>
            ))}
          </div>
          <p>
            Same true class, each map targets its own prediction. Click an error
            below to inspect it.
          </p>
        </article>
      </div>
      <article>
        <small>Highest confidence errors · {wrong.length} total</small>
        <select value={filter} onChange={(e) => F(+e.target.value)}>
          <option value="-1">All labels</option>
          {labels.map((s, i) => (
            <option key={i} value={i}>
              {s}
            </option>
          ))}
        </select>
        <div className="four">
          {wrong.slice(0, 12).map(([id, y, p, v]: number[]) => (
            <button key={id} onClick={() => pick(id)}>
              <img src={"/sample/" + id} />
              <br />#{id} · {labels[y]} → {labels[p]}
              <br />
              {(v * 100).toFixed(3)}%
            </button>
          ))}
        </div>
      </article>
    </>
  );
}
function App() {
  let [key, K] = state<keyof typeof models>("res20"),
    [id, I] = state(3646),
    [file, F] = state<File>(),
    [tab, T] = state(0),
    [r, R] = state<any>(),
    [d, D] = state<any>(),
    [target, choose] = state(-1),
    [error, E] = state("");
  useEffect(() => {
    fetch("/results")
      .then((v) => v.json())
      .then(R)
      .catch(() => E("Results unavailable"));
  }, []);
  useEffect(() => {
    let active = true;
    D(null);
    E("");
    inspect(key, id, file, target)
      .then((v) => {
        if (active) D(v);
      })
      .catch((e) => {
        if (active) E(e.message);
      });
    return () => {
      active = false;
    };
  }, [id, key, file, target]);
  function pick(i: number) {
    choose(-1);
    F(undefined);
    I(i);
    T(0);
    window.scrollTo(0, 0);
  }
  return (
    <>
      <header>
        <strong>
          <svg viewBox="0 0 36 36">
            {[0, 1, 2, 3].map((i) => (
              <rect
                key={i}
                x={2 + i * 4}
                y={14 - i * 4}
                width="20"
                height="20"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              />
            ))}
          </svg>
          Receptive
        </strong>
        <nav>
          {tabs.map((t, i) => (
            <button
              className={i === tab ? "on" : ""}
              key={t}
              onClick={() => T(i)}
            >
              {t}
            </button>
          ))}
        </nav>
        <a href="/study.html" style={{ color: "#2449c1" }}>
          Read the study ↗
        </a>
      </header>
      <main>
        <div className="title">
          <div>
            <small>
              CIFAR-10　 /　{" "}
              {tab === 2 ? "1,000 PAIRED SAMPLES" : "CNN INTERPRETABILITY"}
            </small>
            <h1>{tabs[tab]}</h1>
          </div>
          {tab !== 2 && (
            <select
              value={key}
              onChange={(e) => (
                choose(-1),
                K(e.target.value as keyof typeof models)
              )}
            >
              {Object.entries(models).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          )}
        </div>
        {tab < 2 && (
          <section>
            {[3646, 541, 1, 8791, 11, 13, 3892, 1538, 665, 8803].map((i) => (
              <button
                key={i}
                title={"Sample " + i}
                className={!file && id === i ? "selected" : ""}
                onClick={() => {
                  choose(-1);
                  F(undefined);
                  I(i);
                }}
              >
                <img src={"/sample/" + i} />
              </button>
            ))}
            <label>
              ↑　Upload image
              <input
                hidden
                type="file"
                accept="image/*"
                onChange={(e) => {
                  if (e.target.files?.length) {
                    choose(-1);
                    F(e.target.files[0]);
                  }
                  e.target.value = "";
                }}
              />
            </label>
            {file?.name || "#" + id}
          </section>
        )}
        {error && <p>{error}</p>}
        {tab === 2 ? (
          r && <Study results={r} />
        ) : tab === 3 ? (
          r && <Errors key={key} k={key} r={r[key]} pick={pick} />
        ) : !d ? (
          !error && "Analyzing…"
        ) : tab === 0 ? (
          <Inspector d={d} choose={choose} />
        ) : (
          <Conv d={d} />
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
