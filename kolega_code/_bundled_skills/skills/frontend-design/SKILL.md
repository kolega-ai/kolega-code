---
name: frontend-design
description: >
  Design and build web and app interfaces that look made for their product rather than
  generated: a rolled visual direction, OKLCH colour, real type, composition, pictures,
  plain copy, a fresh-eyes review and a DESIGN.md record. Use before building, designing,
  redesigning or restyling any user interface, including landing pages, business sites,
  dashboards, admin screens, components and their styling. Do not use for backend-only
  work, command-line tools or changes with no visual effect.
license: Apache-2.0
compatibility: >
  scripts/roll.py needs Python 3.8 or newer (standard library only). Uses an image
  generation tool and a sub-agent with a browser when the host provides them, and works
  without either.
metadata:
  author: Kolega
  version: "1.0.0"
  credits: "Draws on ideas from unslop by Damir Sokolovsky (https://heydamir.design/unslop, CC BY 4.0), Impeccable, interface-design, tasteskill and Vercel's Web Interface Guidelines."
---

# Frontend Design

Build interfaces that look as if a careful product team designed them for this product. Generated UI fails in two ways: slop (gradients, glows, blobs, emoji, pills, random spacing, copy that shouts) and sameness (every app landing on the same few looks). Good UI keeps the chrome quiet and exact, puts the richness into what people came for (their data, their photos, the product itself), and looks like it belongs to this product and no other.

Follow this for every new interface and every change to one. For small changes, "Start From What Exists", "Components and States" and "Check Before Finishing" carry most of the weight.

## Start From What Exists

- Before any UI change, look for `DESIGN.md` at the project root and read it. Its tokens are the values to use and its sections say how to use them.
- **The user's words beat `DESIGN.md` and everything in this guidance.** When the user asks for something that conflicts with it, do what they ask and update `DESIGN.md` to match. Keeping things as they are applies to changes you make on your own initiative, never to changes the user asks for.
- If the project has another design system (theme tokens, a component library, established screens), follow it and match its patterns. Don't restyle beyond the request.
- Starter-template defaults are placeholders, not a design: stock shadcn or Tailwind colours, the browser's default font, a "Welcome to your new app" page. Replace them when you build an app's first real screens.
- Use the project's components (for example `components/ui` in shadcn projects) and their variants instead of hand-rolling buttons, inputs, dialogs, menus, tabs or tooltips. Use native elements (`button`, `a`, `label`, `input`) before ARIA.

## Deciding the Look of Something New

This applies to a new app, a new surface with no design to follow, and a user's request for a new look. Decide it yourself and build; don't stop to ask unless the request is genuinely ambiguous.

1. **Read the brief.** Note the product, the person using it, the scene (who, where, in what light) and the mode of each screen: *Operate* (apps, dashboards, admin, settings), *Persuade* (landing pages, business sites, pricing: make the offer clear and show the real thing) or *Read* (docs, articles). Note the real material you have (logo, photos, prices, address, hours) and what is missing.
2. **Roll the look.** Before deciding anything, run `python3 <skill directory>/scripts/roll.py` once (Python 3, standard library only) and build Hand 1 of the three hands it deals. Never pick a look yourself instead: left to choose, models converge on the same few looks, which is why the roll exists. The hands are choices, not assets: you turn them into tokens and pick the fonts. Move to Hand 2 or 3 only when Hand 1 clashes with something real: the user's brand or stated taste, the product's material, or accessibility; write one sentence saying why. The user's own colours, fonts or references always win over the roll. For a new look on an existing design, use a hand `DESIGN.md` records but hasn't used, or roll again.
3. **Turn the hand into decisions:** tokens, fonts, the signature (one detail only this product would have, such as a route line for a delivery app or a live status dot for monitoring, recurring in at least three places), the moment, and the layout of each screen. For a Persuade page, choose the product's world (see "The Product's World") and write the section plan: one line per section with its job, its picture and its composition.
4. **Test it before you build.** *Memory test:* if someone saw one screen and left, what would they describe an hour later? If the honest answer is a mood, the direction isn't committed yet. *Template test:* would it still fit with another product's name on it? Then push the pictures, the type and the signature harder.
5. **Build, then get a fresh-eyes review** (see "Design Review") and fix what it finds.
6. **Record it** in `DESIGN.md` (see "Recording the Design").

## The Common AI Looks

Never land on one of these unless it is the user's own brand:

- a warm off-white or cream ground, a serif display and a terracotta or rust accent
- near-black with one neon accent and glows
- broadsheet hairlines, an italic serif and tracked monospace labels
- flat saturated colour with hard offset shadows
- purple-to-blue gradients, glass cards, blurred blobs

Faces models always reach for don't count as a choice. Don't use these unless the user's brand does: Inter, Roboto, Open Sans, Lato, Montserrat, Poppins, Manrope, Space Grotesk, Plus Jakarta Sans, IBM Plex, DM Sans, DM Serif, Outfit, Instrument Sans, Instrument Serif, Fraunces, Playfair Display, Cormorant, Lora, Crimson, Newsreader, Syne, Bricolage Grotesque, Geist and Hanken Grotesk.

## Colour

- Build the tokens in OKLCH from the dealt strategy and hue `h`; CSS and Tailwind v4 take `oklch()` directly. Starting values, to adjust by eye while keeping contrast:
  - *restrained, light:* ground `oklch(0.985 0.005 h)`, surface `oklch(1 0 0)`, inset `oklch(0.955 0.008 h)`, ink `oklch(0.22 0.02 h)`, ink-2 `oklch(0.45 0.015 h)`, ink-3 `oklch(0.56 0.012 h)`, accent `oklch(0.58 0.17 h)`, accent as text `oklch(0.48 0.15 h)`
  - *restrained, dark:* ground `oklch(0.17 0.01 h)`, surface `oklch(0.21 0.012 h)`, inset `oklch(0.14 0.01 h)`, ink `oklch(0.95 0.01 h)`, ink-2 `oklch(0.78 0.012 h)`, ink-3 `oklch(0.66 0.012 h)`, accent `oklch(0.74 0.15 h)`
  - *committed:* the restrained light ramp plus a field that owns one or two full-width bands, either a deep shade `oklch(0.4 0.11 h)` with light text or a soft tint `oklch(0.94 0.04 h)` with ink; the vivid hue `oklch(0.6 0.17 h)` only on small things
  - *two-tone:* ground `oklch(0.965 0.015 h)`, ink `oklch(0.28 0.09 h)`, accent `oklch(0.5 0.17 h)`
  - *drenched:* ground `oklch(0.26 0.08 h)`, surface `oklch(0.31 0.08 h)`, ink `oklch(0.96 0.02 h)`, accent at the opposite hue `oklch(0.82 0.13 h+180)`
  - *fields:* a white ground with sections alternating between a light tint of the hue `oklch(0.95 0.03 h)` and a neutral `oklch(0.97 0.004 h)`, and an accent `oklch(0.56 0.17 h)`: one hue, never a rainbow of pastels
  - *gallery:* ink `oklch(0.15 0 0)` on white, or the reverse; the primary button is ink
- When `h` is between 40 and 100, keep the grounds neutral (chroma 0.004 or less) so the page doesn't turn cream; the hue lives in the accent, the field or the ink. Lower the chroma if a colour falls out of gamut.
- **Dose:** the bigger the area, the deeper or quieter its colour. Vivid colour (chroma above about 0.15) goes only on small things: a button, a mark, the series that matters. A full-width band or header in a vivid hue is loud, not bold; pinks and magentas get loud fastest.
- Persuade pages can commit: colour owning a region beats accents scattered over a neutral page. In apps, colour owns at most one region (the shell or one summary band) in a deep shade, working surfaces stay near-neutral, and the accent marks only the primary action and the one thing that matters. State colours carry meaning only; show status as a small dot plus a word.
- Define the tokens once as semantic CSS variables (ground, surface, ink, accent) and use those names everywhere, never raw palette classes (`bg-slate-100`) or hex values in components. Text reaches 4.5:1 contrast (3:1 when large); check the pairs with a quick script.
- Depth: dark themes use surface steps and hairlines (ink at 8–12% opacity); light themes use small neutral shadows; one strategy per surface.

## Typography

- **Fonts:** list five real families in the dealt type class that suit the product. They must be on Fontsource or Google Fonts and not on the default list above. Use the dealt candidate number. Install them with `@fontsource/<name>` or `@fontsource-variable/<name>` and import only the weights you use. Never leave the browser default.
- **Sizes:** a few sizes from a ratio.
  - App UI: about 12 meta, 13–14 controls and rows, 14–16 body, 18–24 page titles; weights 400 and 500, 600 for rare emphasis.
  - Persuade pages: h1 56–80 desktop and 36–44 phone, h2 36–48 and 28–32, lead 18–20, body 16–18.
  - **Type carries a Persuade page's character.** A heavy display (700–900) set large is welcome when the face is drawn for it. The hero headline is at least three times the body size, figures that matter (prices, totals, the one number) can be as large as headings, and section headings vary with their importance. If everything squints to the same grey, the hierarchy is too flat.
- **Case:** sentence case everywhere. A condensed display may set one headline in capitals, and the world's own signage (a ticket, a timetable, a workshop board) keeps its capitals. No uppercase tracked labels anywhere else, and no small "eyebrow" label above a heading.
- **Numbers and mono:** numbers that change or line up use `tabular-nums` and one format. Monospace is for code, IDs, prices and times, not a "technical" costume.
- **Setting:** `text-wrap: balance` on headings and `pretty` on body text; body lines of 60–75 characters; tighten tracking only on display sizes (−0.01 to −0.03em).

## Layout and Composition

- **Grid and spacing:** a 4px grid for every margin, padding, gap and fixed height. Equal things are equal: items in one set (team members, prices, plans) share one size and layout. A label and its figure sit together on one line or in one tight stack. Space inside a group is smaller than space between groups, with more space above a heading than below it.
- **Radius** comes from the hand; a nested radius equals the outer radius minus the padding.
- **Focus:** each screen gets one focal point and one primary action.
- **Persuade pages:**
  - **The first screen:** a plain h1 of at most three lines at desktop width: for a local business, the category and the place ("Bike repairs in Kirkstall, Leeds"); for software, what it does for the user ("Get an email when a page you watch changes"), not a "X for Y" label; one hard fact (a price, a place, a date); one primary action and at most one secondary; the dealt hero, showing the real thing whole.
  - **The working action** (book, search, get a quote, order) works in the hero or right after it when the category has one.
  - **Compositions** (name one for every section):
    - *split:* words on one side, the visual on the other; at most two per page, never adjacent
    - *full-bleed:* one picture across the full width, a short line on its calm side
    - *statement:* one sentence or figure at display size with a lot of air
    - *board:* the list itself is the layout (services with large prices, a timetable, a menu), set like a printed board
    - *mosaic:* three to five pictures or panels of different sizes, never equal tiles
    - *line:* a sequence along one line (steps, a route, a timeline), without 01/02/03 numbers
    - *band:* a full-width dark or field-colour band holding one thing (the address and map, the offer)
    - *column:* one calm column (a form, an article) with its context beside it
  - **Order and pace:** order sections by the visitor's questions (what is it, show me, how does it work, what does it cost, can I trust it, what do I do now). Follow a dense section with a quiet one. Each page has at least one full-bleed or band and one statement-scale moment.
  - **Sections:** neighbouring sections never share a composition. Height follows content: no section that is mostly empty space, nothing that only fills in as you scroll, and nothing overlapping the hero's edge above an empty band. Every section answers a visitor's question with facts (prices, times, what happens, where, who); a section that only sets a mood is cut. Show and price the offer before asking for the booking. Put one contrasting band in the second half, and end on a real close: the action again, the address, the hours.
  - **The moment:** build the dealt moment once (twice on a long page) in a section of its own. It looks finished at rest, reads without motion and stays still under reduced motion. Nothing else animates on scroll.
  - **Banned skeletons:** a centred headline over three equal cards; copy beside a picture with a badge row under it; a strip of three or four short claims under the hero ("Independent workshop · Same-day punctures"); numbered steps or sections (01, 02, 03); a row of big stat figures as filler; logo walls; the same heading-left, content-right split repeated down the page.
- **Apps (Operate):**
  - The dealt shell and density, content capped around 1280–1600px, panes flush and separated by hairlines; never cards inside cards or a narrow centred column. Settings and long tasks are pages; dialogs are for short tasks.
  - The product's world lends type, palette, density and one signature move; navigation and controls stay familiar.
  - Realistic sample data, including one state worth seeing (an overdue item, a low-stock line, an empty search).
  - Dashboards lead with what needs action. A stat is a label, a figure and a comparison ("+12% vs last month"), with no decorative icon. One main chart; other data is smaller and different in kind. At most four visible options per decision.
- **Read pages:** a comfortable measure, a section list, generous line height.
- **Mobile:** everything works at 390px wide and stacks in reading order; touch targets at least 44px, inputs at least 16px. In React Native or Expo, use native components and safe areas.

## Pictures

- **What each kind of product needs:**
  - Places and physical products: photographs, the user's own or generated stand-ins of the same kind of thing. List the stand-ins in your final message with the shots that should replace them.
  - Software: its own UI built in code with plausible data, shown big in one real window and **caught mid-task** at the moment it earns its keep (a payment being filed, a change being flagged, a slot being picked), not a finished static list.
  - Services: the work, the tools and the place.
- **Cut-outs sit straight on the page's plain ground.** A transparent picture of an object is never put inside a card, panel, tinted shape or border, never on a tinted field, and gets no drop shadow, in the file or in CSS. Put colour fields in other sections.
- **No decorative filler:** blobs, orbs, mesh gradients, glass, grain, glowing grids, glossy 3D shapes, robots, brains, circuits, sketch-style SVG scenes or mood stock (skies, fog, plant shadows, latte art). Crisp vector drawings of the product's world are welcome for maps, diagrams and details.
- **With an image generation tool** (such as `generate_image`):
  - Write the subject as one plain sentence from the product's world, then the prompt in this order: subject; setting; light and palette, naming the page's ground colour; one style for the whole page; where the subject sits so text has room; no text, letters, logos, UI or watermarks.
  - Ask for a transparent background (.webp) for objects that sit on the page.
  - A generated picture shows no identifiable place other than the business's own: no landmarks, famous buildings, named streets or skylines, which would be wrong or would claim a location.
  - Never generate people presented as the business's own staff, owners, customers or reviewers. Leave slots for the user's team photos, or show the work, the tools and the place. Never caption a generated picture as a real photograph of the business.
  - Pass the first picture as a reference for the next ones so a set keeps its light and colour. Look at every result and regenerate if it shows lettering, a wrong detail or off-palette colour.
  - Keep to a few pictures per page, and never generate what code draws better (charts, UI, icons, logos, diagrams).
- **Without one:** build the visual in code, or leave a clearly sized slot for the user's photo and say so. Never hotlink an image URL you haven't confirmed loads.
- Every image gets real alt text and fixed dimensions.

## The Product's World

Quiet chrome is right for apps. On a Persuade page it reads as a template: the page should feel made inside the product's world, not just painted in its colour.

- **Choose the world** in one line: the place, the trade and the material the product lives in. It shapes the look, never the facts.
- **The hero shows the real thing, whole:** the product, the place, the finished work or the product's own screen. Never a fragment or a symbol standing in for it (one part of the object, an icon, an abstract drawing).
- **The world's material carries the rest:** its printed matter set as typography (the price board, timetable, job sheet, ticket or receipt the trade really uses) in place of generic cards; a drawn map of where it is; a diagram of how it works.
- **One dominant visual idea,** introduced in the hero and echoed in at least three sections.

## Design Review

Your eye isn't fresh once you've built the page. When a new screen or page works, get it reviewed by a sub-agent that can use a browser and doesn't share your context. Give it the URL, the brief in one paragraph, and this review brief: "Take full-page screenshots at 1440px and 390px wide and review them as a design director. Check:
1. the first screen: a plain headline (category and place, or what the software does), one hard fact, one primary action, the real thing shown whole, and whether someone would remember it an hour later
2. composition and order: neighbouring sections with the same layout, stretched or mostly empty sections, no full-bleed, band or statement moment, booking asked for before the offer is shown
3. type and colour: flat hierarchy where everything squints to the same grey; vivid colour over large areas; a cut-out boxed in a card, tinted panel or shadow
4. alignment and spacing: edges off the grid, uneven gaps, cramped or floating elements
5. pictures and the world: generic, inconsistent or lettered pictures; wrong landmarks; generic cards where the world's printed matter belongs; a signature that appears only once
6. copy: anything clever (slogans, wordplay, punchlines, two-part headings), mood prose, self-commentary, sections without facts, invented credentials, too many words
7. slop and sameness: gradients, glows, eyebrows, numbered steps, the common AI looks
8. the phone layout
Reply with a verdict (ship or fix), at most eight fixes in order of impact, each naming the element and the change, and one line on what must be kept."

Make the fixes, then check the changed parts yourself. One round is enough unless the verdict asks for a rebuild. Without a browser sub-agent, do the same review yourself from screenshots.

## Components and States

- Every interactive element has hover, active, disabled and a visible `:focus-visible` ring. Never remove outlines without a replacement.
- Every data view has a loading skeleton shaped like the content, an empty state saying what will appear and the action that fills it, and an error state saying what went wrong and how to recover.
- Long text truncates or wraps without breaking the layout (`min-w-0` on flex children).
- Forms have real labels, correct input types and `autocomplete`, inline errors beside the field and a pending state on submit. Confirm destructive actions in the UI, never with `window.confirm` or `alert`.
- One icon set (lucide in shadcn projects) at one size and stroke, coloured with its text. Icon-only buttons need an `aria-label` and a tooltip. Never emoji as icons or decoration.

## Motion

- Motion explains something or acknowledges input, on one ease-out curve: 100–150ms for hover and press, 150–200ms for menus, 200–300ms for panels and dialogs.
- Transition named properties (`transition-colors`, `transition-opacity`, `transition-transform`), never `transition-all`. Animate transform and opacity, not layout.
- Nothing loops unless it shows real ongoing activity: no `animate-pulse`, `animate-bounce` or `animate-ping` on static things, no floating or shimmering elements, no parallax, no `hover:scale` on cards, no sections flying in.
- Apart from the dealt moment, a page gets at most one short entrance on load. Honour `prefers-reduced-motion`.

## Copy and Content

Copy is not where a page gets its character: type, colour, layout and pictures do that. Keep the text simple.

- **Plain sentences that carry facts:** what it is, who it's for, what it does, what it costs, where and when. Write the copy from those facts before styling, using the product's own nouns.
- **Headings say plainly what the section holds** ("What a repair costs", "Opening hours", "How the year-end report is made").
- **Never be clever:** no slogans, taglines, wordplay, punchlines, two-part headings ("X. Y."), contrast frames ("X, not Y"), rhetorical questions or lines written to sound good rather than to inform. No mood prose about sensations or atmosphere. No commentary on the product's own restraint ("on purpose", "that's the whole tool", "nothing else", runs of "No X. No Y.").
- No virtue words about the business (honest, simply, thoughtful, seamless, effortless), no hype ("AI-powered", "supercharge", "unlock"), no exclamation marks, no greeting headlines.
- **Buttons:** a verb plus an object ("Book a repair"), with the main action worded the same everywhere. Never "Learn more", "Discover", "Explore" or a bare "Get started".
- **Sample names:** avoid the ones models always pick (Priya, Marcus, Maya, Nora, Okafor, Sarah Chen, John or Jane Doe, Acme, Northwind, Contoso, Kestrel, Lumen, Nimbus). Use varied, plausible names that suit the place.
- **No invented claims or credentials:** never invent testimonials, reviews, ratings, user counts, customer or partner logos, integrations, awards, performance figures, registration or licence numbers, qualifications, memberships or years in business. Use what the user gave you; when the brief asks for something you don't have (a team, prices), use plain sample entries without credentials and list them in your final message. Illustrative data inside a product preview is fine when nobody could mistake it for a claim.
- **Errors:** say what happened and what to do next.

## Recording the Design

After building a new look, write `DESIGN.md` at the project root in the DESIGN.md format (https://github.com/google-labs-code/design.md):

- **YAML front matter:** `version: alpha`, `name`, `description`, and the tokens: `colors` (`primary`, `on-primary`, `surface`, `on-surface` and the rest, in `light` and `dark` groups when there are two themes), `typography` (nine to twelve levels from display to label), `rounded`, `spacing`, `motion` and `components` (`button-primary`, `button-secondary`, `input`, `card` and so on), with values exactly as in the CSS variables.
- **Sections, in this order and only those that apply:** Overview (the product, the mode of each surface, the roll's seed and its three hands, the hand used and why if not Hand 1, the signature and the moment), Colors, Typography (the families and why they fit), Layout, Elevation & Depth, Shapes, Motion, Voice & Content Strategy (the facts and the product's terms), Components, Do's and Don'ts.
- Keep it short and true to the code. Update it whenever the look changes, including when the user asks for the change.

## When the User Reacts to the Look

- A specific change ("the font is too fussy", "make it darker"): make it, keep the rest, update `DESIGN.md`.
- A general dislike ("I don't like it"): ask one short question offering two or three concrete alternatives (the next rolled hand, a quieter version, a bolder one). Build the one chosen and rewrite `DESIGN.md`.
- A reference from the user (a site they like, a brand colour) sets the direction from then on. Record it in `DESIGN.md`.

## Never

Gradient text · hue-to-hue gradients on surfaces (unless they are the real brand) · glows and coloured shadows · a coloured bar down one side of a card · a cut-out boxed in a card or tinted panel · emoji as icons · eyebrow labels · numbered steps · clever copy · invented claims or credentials.

## Check Before Finishing

1. **Look at the build.** A new page or screen gets the design review above. For smaller changes, look at the rendered result yourself at desktop and about 390px wide, in both themes when there are two, and in the empty, loading and error states. Fix what you see before reporting.
2. **Scan the files you changed** for the usual tells and fix each hit unless the design calls for it:
   `rg -n "gradient|bg-clip-text|text-transparent|shadow-\[0_0|blur-(2xl|3xl)|animate-(pulse|bounce|ping)|transition-all|hover:scale|uppercase|tracking-(wide|wider|widest)|\[[0-9]+px\]|\b0[1-9]\b" <changed files>`
3. **Scan for invented claims and credentials:**
   `rg -n -i "reviews|rated|trusted by|testimonial|award|registration (no|number)|licen[cs]e (no|number)|\b(GDC|GMC|GPhC)\b|established|since (19|20)[0-9]{2}|\b[0-9][0-9,]*\+ (users|customers|teams|clients)|★|lorem|john doe|acme|northwind" <changed files>`
4. **Confirm:** the memory and template tests pass, none of the common looks, the first screen has a plain headline, one hard fact and one primary action, and `DESIGN.md` is written and matches the CSS.
