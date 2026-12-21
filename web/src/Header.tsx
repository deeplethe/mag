import { GitHubLogoIcon, MoonIcon, ReaderIcon, SunIcon } from "@radix-ui/react-icons";
import { Button, Flex, IconButton, Separator, Tooltip } from "@radix-ui/themes";
import { DeepLetheMark, DeepLetheWordmark } from "./brand";
import { linkTo } from "./router";

export const NAV = [
  { to: "/", label: "Search" },
  { to: "/files", label: "Files" },
  { to: "/history", label: "History" },
];

const DOCS = "https://github.com/deeplethe/mag#readme";

type Props = { path: string; dark: boolean; onToggleDark: () => void };

/** Top bar: product and maker on the left, page tabs in the middle, links and theme switch on the right. */
export function Header({ path, dark, onToggleDark }: Props) {
  return (
    <header className="sticky top-0 z-10 border-b border-[var(--gray-a5)] bg-[var(--color-background)]">
      <div className="grid h-12 grid-cols-[minmax(max-content,1fr)_auto_minmax(max-content,1fr)] items-center gap-4 px-4">
        <Flex align="center" gap="4">
          <a href="/" onClick={linkTo("/")} className="text-[var(--gray-12)] no-underline">
            <span className="font-['Marcellus_SC'] text-[22px] leading-none">MAG</span>
          </a>
          <Separator orientation="vertical" size="1" />
          <a href="https://github.com/deeplethe" target="_blank" rel="noreferrer" className="flex items-center gap-2 text-[var(--gray-12)]">
            {/* mark height = the two text lines ("Made by" cap top to wordmark bottom), centred on them */}
            <DeepLetheMark height={26} />
            <Flex direction="column" gap="1">
              <span className="block text-[10px] leading-[8px] text-[var(--gray-12)]">Made by</span>
              <DeepLetheWordmark height={14} />
            </Flex>
          </a>
        </Flex>

        <nav className="flex gap-1 justify-self-center">
          {NAV.map((n) => {
            const active = n.to === "/" ? path === "/" : path.startsWith(n.to);
            return (
              <Button
                key={n.to}
                asChild
                size="2"
                radius="full"
                color={active ? undefined : "gray"}
                variant={active ? "solid" : "ghost"}
                className="m-0 box-border h-7 px-3"
              >
                <a href={n.to} onClick={linkTo(n.to)} aria-current={active ? "page" : undefined}>
                  {n.label}
                </a>
              </Button>
            );
          })}
        </nav>

        <Flex align="center" gap="2" className="justify-self-end">
          {/* no docs site yet: the repository's README (install, CLI, HTTP API). Text on wide screens, an icon on narrow ones */}
          <Button asChild size="2" variant="ghost" color="gray" className="m-0 box-border hidden h-8 px-3 lg:inline-flex">
            <a href={DOCS} target="_blank" rel="noreferrer">
              Documentation
            </a>
          </Button>
          <Tooltip content="Documentation">
            <IconButton asChild size="2" variant="ghost" color="gray" className="m-0 box-border h-8 w-8 lg:hidden">
              <a href={DOCS} target="_blank" rel="noreferrer" aria-label="Documentation">
                <ReaderIcon width="16" height="16" />
              </a>
            </IconButton>
          </Tooltip>
          <Tooltip content="GitHub">
            <IconButton asChild size="2" variant="ghost" color="gray" className="m-0 box-border h-8 w-8">
              <a href="https://github.com/deeplethe/mag" target="_blank" rel="noreferrer" aria-label="GitHub">
                <GitHubLogoIcon width="16" height="16" />
              </a>
            </IconButton>
          </Tooltip>
          <Tooltip content={dark ? "Light" : "Dark"}>
            <IconButton size="2" variant="ghost" color="gray" className="m-0 box-border h-8 w-8" onClick={onToggleDark} aria-label="Toggle light / dark">
              {dark ? <MoonIcon width="16" height="16" /> : <SunIcon width="16" height="16" />}
            </IconButton>
          </Tooltip>
        </Flex>
      </div>
    </header>
  );
}
