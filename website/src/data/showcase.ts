export const PROMO_FILMS = (["brand", "trueskin", "workflow", "optics"] as const).map((id) => ({
  id,
  src: `${import.meta.env.BASE_URL}videos/promo-${id}.mp4`,
  poster: `${import.meta.env.BASE_URL}videos/promo-${id}-poster.jpg`,
}));

export const RELEASES_STATIC = [
  { version: "v0.4.1", date: "2026-12-25" },
  { version: "v0.4.0", date: "2026-12-12" },
  { version: "v0.3.0", date: "2026-12-11" },
  { version: "v0.2.2", date: "2026-12-09" },
  { version: "v0.2.1", date: "2026-12-09" },
  { version: "v0.2.0", date: "2026-12-09" },
  { version: "v0.1.0", date: "2026-12-08" },
] as const;
