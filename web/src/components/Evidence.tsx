import { FileTextIcon } from "@radix-ui/react-icons";
import { Box, Card, Flex, Link, Text } from "@radix-ui/themes";
import type { Passage } from "../api";
import { contentUrl } from "../files";

/** One evidence passage as a card: rank, title, id, full text. move: places it rose (+) or fell (-) since the last
 * ranking, or "new". */
export function Evidence({ rank, passage, id, focused, move }: { rank: number; passage: Passage; id?: string; focused?: boolean; move?: number | "new" }) {
  const scan = passage.text.trim() === "[page image only]";   // mag.library.NO_TEXT
  return (
    <Card size="2" id={id} variant={focused ? "classic" : "surface"}>
      <Flex gap="4">
        <Flex direction="column" align="end" gap="1" className="w-6 shrink-0">
          <Text size="2" color={focused ? "cyan" : "gray"} weight={focused ? "bold" : "regular"} className="tabular-nums">
            {rank}
          </Text>
          <Move move={move} />
        </Flex>
        <Box className="min-w-0 flex-1">
          <Flex align="baseline" gap="2" wrap="wrap">
            <Text size="3" weight="bold">
              {passage.title || "(untitled)"}
            </Text>
          </Flex>
          {passage.source && (   // a passage of the file library: the document it came from, opened from the file manager (at its page)
            <Link
              href={contentUrl(passage.source) + (passage.page ? `#page=${passage.page}` : "")}
              target="_blank"
              rel="noopener"
              size="1"
              color="gray"
              className="inline-flex items-center gap-1"
            >
              <FileTextIcon width="12" height="12" />
              {passage.source}
              {passage.page ? ` · p. ${passage.page}` : ""}
            </Link>
          )}
          {scan ? (
            <Text as="p" size="2" mt="1" color="gray">
              Scanned page without a text layer: found by its image.
            </Text>
          ) : (
            <Text as="p" size="2" mt="1" className="leading-relaxed">
              {passage.text}
            </Text>
          )}
        </Box>
        {passage.image && (   // the page it is on
          <a href={passage.image} target="_blank" rel="noopener" className="shrink-0 self-start" title={`Page ${passage.page}`}>
            <img
              src={passage.image}
              alt={`Page ${passage.page}`}
              loading="lazy"
              className={`${scan ? "w-40" : "w-20"} rounded-[var(--radius-2)] border border-[var(--gray-a5)] bg-white`}
            />
          </a>
        )}
      </Flex>
    </Card>
  );
}

function Move({ move }: { move?: number | "new" }) {
  if (move === undefined || move === 0) return null;
  const [text, color] = move === "new" ? ["new", "var(--accent-11)"] : move > 0 ? [`▲${move}`, "var(--green-11)"] : [`▼${-move}`, "var(--gray-10)"];
  // keyed by the value so each change replays the entrance
  return (
    <span key={String(move)} className="mag-enter text-[10px] leading-none tabular-nums" style={{ color }}>
      {text}
    </span>
  );
}
