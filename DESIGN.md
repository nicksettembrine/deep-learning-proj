# Design notes

How the app looks and reads, and why. The app is meant to grow into a tool that physical
therapists, doctors and researchers would use, so it should look calm and clinical and put the
data first.

## Principles

- The data is the only thing with strong color. Everything else is gray, white or black.
- Every label says what something is. No marketing language.
- Motion only when it explains something (a prediction appearing, the app working).
- Nothing decorative. Every graphic is drawn from the real data or the real model.

## Color

Activity colors come from the Okabe-Ito and Paul Tol palettes, which are designed for people
with color blindness. I checked every pair under simulated protanopia, deuteranopia and
tritanopia so no two activities look alike. Signal and axis colors never reuse an activity
color, so a signal line is never mistaken for a label. The app shows only the left-wrist
sensor, because that is the only sensor the models use.

| Use | Color |
|---|---|
| Walking | `#4477AA` slate blue |
| Descending stairs | `#E69F00` ochre |
| Ascending stairs | `#882255` wine |
| Driving | `#332288` indigo |
| Clapping | `#CC3311` brick |
| Non-study time | `#E5E5EA` light gray |
| Wrist signal | `#48484A` graphite (one calm color; the activity bands carry the color) |
| x / y / z axes | `#FF3B30`, `#32ADE6`, `#1D1D1F` |

Interface colors (in `src/index.css`): page `#f5f5f7`, cards `#ffffff`, text `#1d1d1f`,
secondary text `#6e6e73`, buttons `#0071e3`, links `#0066cc`.

## Type

The system font, San Francisco on Apple devices. The product is meant for an Apple Watch and
iPhone, so the app uses the type people already read on those devices.
Sizes come from one fixed scale, set as variables at the top of `src/index.css`. It has 12 px for
chart labels, 14 px for labels and secondary text, 15 px for body text and controls, 17 px for longer
text, and 21 px for headings and the summary numbers, plus the page titles. Semibold for titles
and numbers only.
Labels are in sentence case, never all caps.

## Layout

Content is left aligned. The Data Viewer sits straight on a white page with no card around it,
so the recording is the only thing on screen, and its parts are split by thin lines. The other
tabs use flat white panels with a thin border, 24 px apart, on a light gray page. Tables have
thin row lines and no boxes. Spacing uses only 2, 4, 6, 8, 12, 16, 24, 32 and 40 px. Controls
have 6 px corners and panels 10 px, with no pill shapes, glass effects or panel shadows. Controls that
switch a view are segmented controls, and there is one blue button per area for the main action.

Time is written one way everywhere (`src/timeFormat.js`). A point in a recording is clock time
from the start (6:04), and a length is seconds under a minute (12 s) or decimal minutes (3.7 min).

## Motion

One deliberate moment: a real 4-second walking signal from the data draws itself when the app
opens. The same trace sits next to the app name, redraws on each tab change, and loops while the
app is working. The upload box holds the same trace in gray; it turns blue and draws in a loop
while a file is dragged over it or being read. Other motion only answers something the user did: new predictions reveal left to
right, zooming to an annotation glides instead of jumping, and the mini-map under the plot slides
open only once the user zooms in (zoomed out, it would repeat the Activity band).
On the Model tab, the dilation diagram draws in one row at a time from the output down to the
input, then lights up the part of a real walking signal that the output can see, so the
difference between 0.25 s and 1.81 s is something you watch happen. Cards do not move on hover and
pages do not fade in. All motion is off for people who set "reduce motion" on their computer.

## Writing

App text is written for clinicians and researchers: short and formal, with no first person.
Instructions are not printed on the pages. The Quick start guide in the Data Viewer walks
through each control instead, and the detail behind the results is in the report. Numbers are
rounded the way you would say them. No bold labels in running text, no slogans.
