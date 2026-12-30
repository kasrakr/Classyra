import { Moon, Sun } from "lucide-react";
import { Link, NavLink } from "react-router";
import { AREAS } from "@/app/navigation";
import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { setTheme, useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";
import { Brand } from "./Brand";

export function TopBar() {
  const theme = useTheme();
  const next = theme === "dark" ? "light" : "dark";
  return (
    <header className="flex flex-wrap items-center gap-x-8 border-b border-border px-4 md:px-8">
      <Link to="/" className="py-3" aria-label="Classyra, go to Overview"><Brand /></Link>
      <nav aria-label="Library" className="order-last -mx-1 flex w-full gap-5 overflow-x-auto px-1 md:order-none md:w-auto">
        {AREAS.map((area) => (
          <NavLink
            key={area.path}
            to={area.path}
            end={area.path === "/"}
            className={({ isActive }) =>
              cn("border-b-2 py-3 whitespace-nowrap", isActive ? "border-signal font-medium" : "border-transparent text-muted-foreground hover:text-foreground")
            }
          >
            {area.label}
          </NavLink>
        ))}
      </nav>
      <div className="ml-auto">
        <Tooltip label={`Switch to ${next} theme`}>
          <Button variant="ghost" size="icon" aria-label={`Switch to ${next} theme`} onClick={() => setTheme(next)}>
            {theme === "dark" ? <Sun aria-hidden /> : <Moon aria-hidden />}
          </Button>
        </Tooltip>
      </div>
    </header>
  );
}
