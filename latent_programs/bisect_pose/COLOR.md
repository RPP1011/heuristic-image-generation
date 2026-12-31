# Second pass on the two misses

The preset airplane test already passes the weak red / blue and order
check. At seed 1049 only frisbee and laptop fail among the 80 nouns.
Both recover with direct RGB. Keep both and compare the existing
Lab paint path with its palette replaced, its material mask replaced,
or both replaced. Freeze the ordinary scene in each case. Also keep the
ordinary palette and partially lift the lower bound of the material
blend to 0.5 only when the initial predicted mean requested channel
contrast is below 48 bytes. Use opacity-squared weights, no pixels from
a render. This explicitly trades off the preservation of contrasting
markings. Change only the failing occurrence. Record how many colors
are changed and how many were previously left alone. This diagnostic
only handles red and blue. No new fitting or promotions to default.

Report all outcomes separately on the development seed and the
remaining three fixed seeds of the same 80 words. These are new draws
of existing concepts. Forecast before scoring. Use the existing metric
and visibility masks. No claim about shape, identities or novel words.
