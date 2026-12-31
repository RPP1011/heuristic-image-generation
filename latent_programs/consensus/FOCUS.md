# Does the speaker mainly discuss this subject?

The [region inventory](../run/consensus/candidates.json) suggests
testing whether a single reliable set of three can be identified
for each word, separately from finding six distinct poses. This
follow-up is exploratory. We have seen earlier results on these
same development panels. Use no label to construct the rankings.

Take the three highest scores per original term on each panel,
breaking ties by smaller numeric photo ID. Keep fewer when needed
and report the shortfalls. Start with generic appearance and the
full isolation score separately. Compare three additions to the
isolation score.

1. Prefer large areas, adding twice the square root of the area fraction.
2. Prefer a short description where the name occurs early and often.
   For each transcript containing the name, score the fraction of
   words that are the name and how few words precede its first use.
   Use the mean over those transcripts. This control uses no new
   spatial information.
3. Add to the language score the fraction of the speaker's full
   pointing trajectory spent inside the region above chance by
   area. Use the same narration as the main gesture in the
   primary study. Contrast with the same trajectory translated
   half an image on both axes with wraparound. This tests whether
   continued attention beyond the immediate gesture gives helpful
   spatial evidence.

Save all rankings before combining them with the previously sealed
evaluation rows. Keep all mentions with missing masks. Compare mean
intersection over union and precision per word, counting missing
targets as zero. Report the other-object fraction and the fraction
with missing targets as well. Require the final rule to beat all
other methods on the first two metrics in each panel, with 95%
paired intervals from the same word bootstrap as the primary study.
Report all outcomes. This test alone cannot justify changing the
generator or prove that selected observations can be aligned.
