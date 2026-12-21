// A ranked list of passages that animates between rankings: a passage that stays slides from its old place to its
// new one (FLIP), a new one fades in (staggered), and each card shows how far it moved. The same passages flow from
// stage to stage and from one search to the next, so the eye can follow them.
import { useLayoutEffect, useMemo, useRef } from "react";
import type { Passage } from "../api";
import { Evidence } from "./Evidence";

type Props = {
  ranked: Passage[];
  /** an older list shown until this one has results: dimmed, and the start of the animation */
  stale?: boolean;
  idPrefix?: string;
  focus?: number | null;
};

const EASE = "cubic-bezier(.2,.7,.2,1)";

export function RankedList({ ranked, stale, idPrefix, focus }: Props) {
  const nodes = useRef(new Map<string, HTMLDivElement>());
  const tops = useRef(new Map<string, number>()); // offsetTop of each card at the last change
  const order = useRef<string[]>([]); // ids at the last change (for the moved-by marks)
  const key = ranked.map((p) => p.id).join("|");
  // how far each passage moved, worked out once per new ranking (the list re-renders every 100 ms while running)
  const moves = useMemo(() => {
    const prev = order.current, m = new Map<string, number | "new">();
    if (stale || !prev.length) return m;
    ranked.forEach((p, i) => {
      const was = prev.indexOf(p.id);
      m.set(p.id, was < 0 ? "new" : was - i);
    });
    return m;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, stale]);

  useLayoutEffect(() => {
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const next = new Map<string, number>();
    let fresh = 0;
    for (const p of ranked) {
      const el = nodes.current.get(p.id);
      if (!el) continue;
      next.set(p.id, el.offsetTop);
      if (still) continue;
      const before = tops.current.get(p.id);
      if (before === undefined) {
        el.animate([{ opacity: 0, transform: "translateY(12px)" }, { opacity: 1, transform: "none" }], {
          duration: 360, delay: Math.min(fresh++, 12) * 40, easing: EASE, fill: "backwards",
        });
      } else if (Math.abs(before - el.offsetTop) > 1) {
        el.animate([{ transform: `translateY(${before - el.offsetTop}px)` }, { transform: "none" }], { duration: 520, easing: EASE });
      }
    }
    tops.current = next;
    order.current = ranked.map((p) => p.id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return (
    <div className={`relative flex flex-col gap-3 transition-opacity duration-300 ${stale ? "opacity-40" : ""}`}>
      {ranked.map((p, i) => {
        const move = moves.get(p.id);
        return (
          <div
            key={p.id}
            ref={(el) => {
              if (el) nodes.current.set(p.id, el);
              else nodes.current.delete(p.id);
            }}
          >
            <Evidence rank={i + 1} passage={p} id={idPrefix ? `${idPrefix}-${i + 1}` : undefined} focused={focus === i + 1} move={move} />
          </div>
        );
      })}
    </div>
  );
}
