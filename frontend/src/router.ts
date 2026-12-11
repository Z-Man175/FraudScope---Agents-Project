import { useEffect, useState } from "react";
import { flushSync } from "react-dom";

// Tiny hash router: #/cases/D/CASE_123 -> ["cases", "D", "CASE_123"].
// Navigation is wrapped in a view transition where supported (progressive enhancement),
// and focus moves to the new page's heading afterwards so keyboard and screen reader users keep context.

export type Route = string[];

const parse = (): Route =>
  decodeURIComponent(window.location.hash.replace(/^#\/?/, ""))
    .split("/")
    .filter(Boolean);

let setters: ((r: Route) => void)[] = [];

function focusHeading() {
  const h = document.querySelector<HTMLElement>("main h1[tabindex='-1']");
  h?.focus({ preventScroll: true });
}

function apply(route: Route) {
  const update = () => flushSync(() => setters.forEach((s) => s(route)));
  if (!document.startViewTransition) {
    update();
    window.scrollTo({ top: 0 });
    focusHeading();
    return;
  }
  const t = document.startViewTransition(() => {
    update();
    window.scrollTo({ top: 0 });
  });
  t.finished.finally(focusHeading);
}

window.addEventListener("hashchange", () => apply(parse()));

export function navigate(path: string) {
  const target = "#/" + path.replace(/^\/+/, "");
  if (window.location.hash === target) return;
  window.location.hash = target; // hashchange -> apply()
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(parse);
  useEffect(() => {
    setters.push(setRoute);
    return () => {
      setters = setters.filter((s) => s !== setRoute);
    };
  }, []);
  return route;
}

export const href = (path: string) => "#/" + path.replace(/^\/+/, "");
