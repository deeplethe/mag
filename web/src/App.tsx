import { useCallback, useEffect, useState } from "react";
import type { Activity } from "./activity";
import { ModelPanel } from "./components/ModelPanel";
import { Container, Flex, SegmentedControl, Text, Theme } from "@radix-ui/themes";
import { Header } from "./Header";
import { ChatPage } from "./pages/ChatPage";
import { FilesPage } from "./pages/FilesPage";
import { SearchPage } from "./pages/SearchPage";
import { usePath } from "./router";
import { KEYS, useStored } from "./settings";
import { theme } from "./theme";

const APPEARANCE_KEY = "mag-appearance";

export default function App() {
  const path = usePath();
  const [dark, setDark] = useState(() => localStorage.getItem(APPEARANCE_KEY) === "dark");
  useEffect(() => {
    localStorage.setItem(APPEARANCE_KEY, dark ? "dark" : "light");
  }, [dark]);
  const [mode, setMode] = useStored<"search" | "chat">(KEYS.mode, "search");
  // what each mode's running search is doing, for the model view (the shown mode's)
  const [acts, setActs] = useState<{ search: Activity; chat: Activity }>({ search: null, chat: null });
  const onSearch = useCallback((a: Activity) => setActs((s) => (s.search === a ? s : { ...s, search: a })), []);
  const onChat = useCallback((a: Activity) => setActs((s) => (s.chat === a ? s : { ...s, chat: a })), []);
  const switcher = (
    <SegmentedControl.Root value={mode} onValueChange={(v) => setMode(v as "search" | "chat")} size="2" className="self-start">
      <SegmentedControl.Item value="search">Search</SegmentedControl.Item>
      <SegmentedControl.Item value="chat">Chat</SegmentedControl.Item>
    </SegmentedControl.Root>
  );

  return (
    <Theme {...theme} appearance={dark ? "dark" : "light"}>
      <Header path={path} dark={dark} onToggleDark={() => setDark((d) => !d)} />
      {/* the model on the left stays put; the right half is search or chat. Both modes stay mounted, so a running or
          finished search or conversation survives switching */}
      <div hidden={path !== "/"} className="lg:grid lg:grid-cols-2">
        <ModelPanel activity={acts[mode]} dark={dark} />
        <div className="min-w-0">
          <div hidden={mode !== "search"}>
            <SearchPage switcher={switcher} onActivity={onSearch} />
          </div>
          <div hidden={mode !== "chat"}>
            <ChatPage switcher={switcher} onActivity={onChat} />
          </div>
        </div>
      </div>
      {path.startsWith("/files") && <FilesPage pathname={path} />}
      {path.startsWith("/history") && <Upcoming title="History" note="Past searches, with every step replayable. The backend already keeps them; this page comes next." />}
      {path !== "/" && !path.startsWith("/files") && !path.startsWith("/history") && <Upcoming title="Page not found" note={path} />}
    </Theme>
  );
}

function Upcoming({ title, note }: { title: string; note: string }) {
  return (
    <Container size="3" px="5" py="8">
      <Flex direction="column" gap="2">
        <Text size="5" weight="bold">
          {title}
        </Text>
        <Text size="2" color="gray">
          {note}
        </Text>
      </Flex>
    </Container>
  );
}
