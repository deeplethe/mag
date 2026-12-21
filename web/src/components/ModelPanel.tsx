// The left half of the home page on wide screens: the model, lit up by the depth working now, centred and kept in
// view while the right half scrolls. Shared by search and chat, so switching modes leaves it where it is.
import { Suspense, lazy, useEffect, useState } from "react";
import type { Activity } from "../activity";

// three.js is large: load the model view only when it is shown (wide screens)
const ModelStack = lazy(() => import("./ModelStack").then((m) => ({ default: m.ModelStack })));

export function ModelPanel({ activity, dark }: { activity: Activity; dark: boolean }) {
  const wide = useWide();
  return (
    <div className="hidden lg:block">
      <div className="sticky top-[49px] flex h-[calc(100vh-49px)] items-center justify-center">
        <div className="h-[min(640px,78vh)] w-full px-4">
          {wide && (
            <Suspense fallback={null}>
              <ModelStack activity={activity} dark={dark} />
            </Suspense>
          )}
        </div>
      </div>
    </div>
  );
}

/** Whether the window is wide enough for the model view (Tailwind lg: 1024px). */
function useWide(): boolean {
  const q = "(min-width: 1024px)";
  const [wide, setWide] = useState(() => window.matchMedia(q).matches);
  useEffect(() => {
    const m = window.matchMedia(q);
    const on = () => setWide(m.matches);
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, []);
  return wide;
}
