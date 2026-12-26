import { useEffect, useState } from "react";
import type { Profile, Replay, Row, View } from "./types";
import { delta, get, human, num, params, pct } from "./types";
import { largest, Legend, Marks, PaneHead, Plot } from "./visual";
import "./product.css";

const gw = (x: number) => num(x / 1000, 2) + " GW";
const hr = (x: unknown) => String(x).padStart(2, "0") + ":00";
const windowText = (r: Row) => hr(r.start_hour) + " – " + hr(r.end_hour);
type Raw = {
  date: string;
  actual_mw: number;
  p50_mw: number;
  p10_mw: number;
  p90_mw: number;
  baseline_mw: number;
  start_hour: number;
  end_hour: number;
  gap_mw: number;
  split: string;
};
type Hour = {
  hour: number;
  net_mw: number | null;
  solar_mw: number | null;
  wind_mw: number | null;
  demand_mw: number | null;
};
export const product: Profile = {
  name: "Afterlight",
  eyebrow: "California ISO   /   Power systems",
  page: "Planner",
  title: "Evening ramp planner",
  subtitle:
    "Explore how quickly demand rises after subtracting wind and solar generation.",
  logo: (
    <svg viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path fill="#ffb753" d="M2 24a18 18 0 0 1 36 0H2Z" />
      <path
        stroke="#f08138"
        strokeWidth="3.5"
        strokeLinecap="round"
        d="M5 29h30M10 35h20"
      />
      <path
        d="M4 22h8l3-5 4 5 7-12 4 6h6"
        stroke="#161a22"
        strokeWidth="2.4"
        strokeLinejoin="round"
      />
    </svg>
  ),
  palette: ["#ffb963", "#83bcff", "#a84b08", "#2865b6"],
  color: [0.88, 0.42, 0.1],
  axis: (x) => num(x / 1000, 1) + " GW",
  unit: "Observed ramp",
  levelName: "Three-hour capacity",
  groupName: "Area",
  stepName: "day lag",
  baseName: "Previous week",
  seriesName: "Evening ramps over time",
  rowName: "evening",
  value: gw,
  levelText: (x) => num(x / 1000, 1) + " GW",
  dateText: human,
  defaultSettings: { start: "2025-01-01", end: "2025-12-31", level: 17000 },
  threshold: (d) => d.level,
  meta: async () => {
    const evidence = await get<{
      source: {
        balancing_authority: string;
        output: { rows: number; missing_value_rows: number };
      };
      metrics: { fit_through: string };
    }>("evidence");
    return {
      default_group: evidence.source.balancing_authority,
      default_horizon: 7,
      groups: [
        { id: evidence.source.balancing_authority, label: "California ISO" },
      ],
      horizons: [7],
      source: "US EIA · Form EIA-930",
      source_url: "https://www.eia.gov/electricity/930-content/about.html",
      methodology:
        "The model uses " +
        num(evidence.source.output.rows) +
        " hourly records in Pacific time. The training cutoff was " +
        human(evidence.metrics.fit_through) +
        ". The 2024 validation period and 2025 test period were held out.",
      limitations:
        num(evidence.source.output.missing_value_rows) +
        " hours have missing measurements. Incomplete evenings and dates missing the prior week’s result are excluded. The archive may contain revisions. Reported generation excludes unmetered rooftop systems.",
    };
  },
  async replay(q, s) {
    const raw = await get<{
      bounds: Replay["bounds"];
      rows: Raw[];
      summary: Record<string, number>;
      capacity_mw: number;
    }>(
      "replay?" + params({ capacity_mw: q.level, start: q.start, end: q.end }),
      s,
    );
    return {
      group: q.group,
      horizon: q.horizon,
      level: raw.capacity_mw,
      bounds: raw.bounds,
      control: { min: 0, max: 25000, step: 100, default: 17000 },
      rows: raw.rows.map((x) => ({
        date: x.date,
        actual: x.actual_mw,
        lower: x.p10_mw,
        upper: x.p90_mw,
        forecast: x.p50_mw,
        baseline: x.baseline_mw,
        gap_mw: x.gap_mw,
        start_hour: x.start_hour,
        end_hour: x.end_hour,
        split: x.split,
      })),
      summary: {
        ...raw.summary,
        mae: raw.summary.mae_mw,
        baseline_mae: raw.summary.baseline_mae_mw,
      },
    };
  },
  focus: (d) => largest(d.rows, (r) => r.actual),
  kpis: ({ data: d }) => {
    const s = d.summary;
    return [
      {
        label: "Largest ramp",
        value: gw(s.peak_mw),
        note: human(product.focus(d).date) + " · 3 hours",
      },
      {
        label: "Above capacity",
        value: num(s.exceedances) + " / " + s.n,
        note: pct(s.exceedances / s.n) + " of evenings",
      },
      {
        label: "Mean absolute error",
        value: gw(s.mae),
        note: delta(s.mae, s.baseline_mae),
        good: s.mae === s.baseline_mae ? undefined : s.mae < s.baseline_mae,
      },
      {
        label: "Interval coverage",
        value: pct(s.coverage),
        note: "80% target · " + s.p90_misses + " above band",
        good: s.coverage >= 0.8,
      },
    ];
  },
  extra: ({ row: r, data: d }) => [
    ["Peak window (PT)", windowText(r)],
    ["Gap", gw(Number(r.gap_mw))],
    ["Evaluation", String(r.split)],
    ["Mean gap", gw(d.summary.mean_gap_mw)],
  ],
  methods: [
    [
      "Find the evening rise",
      "Net load equals reported demand minus wind and solar. For each evening we compare six windows ending from 17:00 to 22:00 Pacific and keep the largest three-hour change.",
    ],
    [
      "Forecast from earlier weeks",
      "Three gradient-boosted quantile models learn deviations from the median of up to four previous same-weekday ramps. The most recent measurement is seven calendar days old. Calendar seasonality and weekday are also inputs.",
    ],
    [
      "Review capacity",
      "A gap is the part of the observed rise above the selected capacity. A gigawatt is 1,000 megawatts. This compares power levels three hours apart, with no energy storage or dispatch simulation.",
    ],
  ],
  sideNote:
    "Capacity is a planning assumption. A gap does not establish that the grid experienced an outage.",
  columns: [
    { label: "Window • PT", render: windowText },
    { label: "Gap", render: (r) => gw(Number(r.gap_mw)) },
    { label: "Split", render: (r) => String(r.split) },
  ],
};
export function Inputs(_props: { v: View }) {
  return null;
}
export function Detail({ v }: { v: View }) {
  const r = v.row,
    [day, save] = useState<{ date: string; hours: Hour[] }>(),
    [err, set] = useState(false),
    [tries, retry] = useState(0);
  const [mode, change] = useState(false);
  useEffect(() => {
    const c = new AbortController();
    set(false);
    get<{ date: string; hours: Hour[] }>("days/" + r.date, c.signal)
      .then((x) => {
        if (!c.signal.aborted) save(x);
      })
      .catch(() => {
        if (!c.signal.aborted) set(true);
      });
    return () => c.abort();
  }, [r.date, tries]);
  const hs = day?.date === r.date ? day.hours : [];
  const first = hs.findIndex((a) => a.hour === r.start_hour),
    last = hs.findIndex((a) => a.hour === r.end_hour);
  const series = mode
    ? [
        {
          label: "Demand",
          color: "var(--second)",
          values: hs.map((a) => a.demand_mw),
        },
        {
          label: "Solar",
          color: "var(--accent)",
          values: hs.map((a) => a.solar_mw),
          fill: true,
        },
        {
          label: "Wind",
          color: "var(--good)",
          values: hs.map((a) => a.wind_mw),
        },
      ]
    : [
        {
          label: "Net load",
          color: "var(--accent)",
          values: hs.map((a) => a.net_mw),
          weight: 2.8,
          fill: true,
        },
      ];
  const labels = hs.map(
    (a, i) =>
      hr(a.hour) +
      (hs.filter((b) => b.hour === a.hour).length > 1
        ? a.hour === hs[i - 1]?.hour
          ? " PST"
          : " PDT"
        : ""),
  );
  return (
    <>
      <PaneHead
        v={v}
        heading="Daily load profile"
        desc={
          "Pacific time · " +
          (r.split === "test" ? "Test period" : "Validation period")
        }
      />
      <div className="line trace">
        <Legend
          items={[
            ...series.map((s) => [s.label, s.color] as [string, string]),
            ["Peak window", "var(--band)"],
          ]}
        />
        <button
          className="smallButton"
          aria-pressed={mode}
          onClick={() => change(!mode)}
        >
          {mode ? "Net load" : "Show inputs"}
        </button>
      </div>
      <div className="chartArea">
        {err ? (
          <div className="error">
            <p>Could not retrieve the hourly series.</p>
            <button onClick={() => retry(tries + 1)}>Retry</button>
          </div>
        ) : !hs.length ? (
          <div className="chartWait" role="status">
            Loading profile…
          </div>
        ) : (
          <>
            <Plot
              labels={labels}
              series={series}
              value={gw}
              tick={(x) => num(x / 1000, 1) + " GW"}
              shade={[first, last]}
              aria="Hourly power in gigawatts"
              height={226}
            />
            {hs.some((h) => h.net_mw === null) && (
              <p className="missing">
                Gaps mark hours without a reported value.
              </p>
            )}
          </>
        )}
      </div>
      <Marks
        items={[
          ["Peak window", windowText(r)],
          ["Observed rise", gw(r.actual), "var(--accent)"],
          ["Forecast", gw(r.forecast), "var(--second)"],
        ]}
      />
    </>
  );
}
export function Scenario({ v }: { v: View }) {
  const { data: d, row: r } = v,
    s = d.summary,
    n = s.exceedances;
  return (
    <div className="summary">
      <div className="line">
        <b>Exposure across evenings</b>
        <strong className="accentText">{pct(n / s.n)}</strong>
      </div>
      <div
        className="segments"
        aria-label={n + " of " + s.n + " above capacity"}
      >
        {d.rows.map((a) => (
          <i key={a.date} className={Number(a.gap_mw) > 0 ? "above" : ""} />
        ))}
      </div>
      <div className="line mini">
        <span>Within · {s.n - n}</span>
        <span>Above · {n}</span>
      </div>
      <div className="values">
        <small>Worst gap</small>
        <b>{gw(s.worst_gap_mw)}</b>
        <small>Average gap, all days</small>
        <b>{gw(s.mean_gap_mw)}</b>
        <small>{human(r.date, true)} gap</small>
        <b className={Number(r.gap_mw) ? "caution" : "good"}>
          {gw(Number(r.gap_mw))}
        </b>
      </div>
    </div>
  );
}
