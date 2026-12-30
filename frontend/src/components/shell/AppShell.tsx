import { useEffect, useRef } from "react";
import { Outlet, useLocation } from "react-router";
import { TaskWatcher } from "@/features/tasks/TaskWatcher";
import { ProcessRail } from "./ProcessRail";
import { StatusBar } from "./StatusBar";
import { TopBar } from "./TopBar";

export function AppShell() {
  const { pathname } = useLocation();
  const main = useRef<HTMLElement>(null);
  const previous = useRef(pathname);
  // Move focus to the content after navigation so keyboard and screen-reader users follow.
  useEffect(() => {
    if (previous.current !== pathname) main.current?.focus({ preventScroll: true });
    previous.current = pathname;
  }, [pathname]);

  return (
    <div className="flex min-h-dvh flex-col">
      <a href="#content" className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:bg-surface focus:p-2">Skip to content</a>
      <TopBar />
      {/* The rail belongs to the working context, not to the library pages. */}
      {(/^\/(workflow|studio|training|compare|runs\/)/.test(pathname) || /^\/datasets\/(?!synthetic)./.test(pathname)) && <ProcessRail />}
      <main id="content" ref={main} tabIndex={-1} className="flex-1 outline-none">
        <Outlet />
      </main>
      <StatusBar />
      <TaskWatcher />
    </div>
  );
}
