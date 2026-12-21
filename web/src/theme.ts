import type { ThemeProps } from "@radix-ui/themes";

// One place for the look (Radix Themes playground settings): cyan accent, gray matched to it,
// light by default (the header switches to dark), medium radius, 100% scaling, translucent panels.
export const theme: ThemeProps = {
  appearance: "light",
  accentColor: "cyan",
  grayColor: "auto",
  radius: "medium",
  scaling: "100%",
  panelBackground: "translucent",
};
