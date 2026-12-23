# A label confirms the dart: design

Date: 2026-12-23. Size: a small change. Ships as 0.16.0. Approved by the owner
2026-12-23.

## Why

The owner labels darts while playing. After clicking a dart's tip in the
labeller they still have to confirm the same dart in History, although the click
landed in the number the scorer called. When the click lands in another number,
the labeller says so and saves, and the owner then has to find the dart in
History and type the right segment.

## How it behaves

- Saving a picture's labels confirms each dart in that save whose clicked tip
  lies in the segment the record holds, as pressing "right" in History would.
- When the click lies in another segment, nothing changes by itself: a click
  beside a wire can fall on the wrong side. The dart's row in History shows
  "label says Single 12" with a button, "use it", that corrects the dart. "Right"
  keeps the recorded segment and takes the note away.
- Only for a dart nobody has reviewed yet. One already confirmed, corrected or
  added by hand is left alone, in the record and on the page.
- Only for a tip clicked on the real point: a guess for a hidden tip proves
  nothing.
- Only on the dart's own first picture: a dart knocked by a later one is clicked
  again where it was moved to, not where it scored.
- Only when the click can be turned into a segment: a calibration is loaded and
  the session started after it was last written, the rule the labeller's own
  check already uses.
- Labels saved before this version confirm nothing until they are saved again.
- Clearing or changing a label later never takes a confirmation back.

## Approaches

1. **The server confirms in the record when the label is saved (picked).** The
   statistics, the review count and the running scorer all follow without
   knowing about labels.
2. History works out "confirmed by its label" each time it is drawn. Keeps
   labelling away from the record, but every reader of the record would need the
   same rule.

This ends the rule that labelling never writes the record.

## Must never happen

- A label that was saved is reported as failed, or lost, because the record could
  not be written.
- Labelling changes a segment or a score.
- A reviewed dart loses its status.
