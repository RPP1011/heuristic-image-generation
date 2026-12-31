# When the detector finds both subjects and the caption still loses

These are all 33 pair images where Atelier's top detection for each requested category reached 0.5 confidence but OpenCLIP ranked another caption higher. The reference rank uses the same prompt and seed. This conditional sample is selected on Atelier's failures. Use the [overall results](README.md) for comparisons across systems.

Extract the [pair gallery](natural.zip?raw=true) and open `viewer.html`. Select the numbered prompt and seed shown. The last column gives the zero-based image key used in [the raw scores](logs.zip?raw=true). Ranks are out of 48.

| Viewer | Seed | Caption | Classes | Atelier rank | SANA-Sprint rank | Key |
|---:|---|---|---|---:|---:|---|
| 1 | B | A pizza with lots of greens and meat is sitting on the table. | pizza, dining table | 2 | 1 | 00-1 |
| 2 | A | A pizza with tomatoes on it sitting on a table in a restaurant. | pizza, dining table | 7 | 2 | 01-0 |
| 2 | B | A pizza with tomatoes on it sitting on a table in a restaurant. | pizza, dining table | 4 | 1 | 01-1 |
| 4 | A | People are waiting for the bus with umbrellas. | bus, umbrella | 3 | 1 | 03-0 |
| 4 | B | People are waiting for the bus with umbrellas. | bus, umbrella | 2 | 1 | 03-1 |
| 5 | A | a cabinet with vases pots bowls cups and other china | vase, bowl | 3 | 1 | 04-0 |
| 6 | B | School buses, cars and trucks sit at a red light at a busy corner | bus, car | 2 | 1 | 05-1 |
| 8 | B | some cars a yellow fire hydrant and some buildings | car, fire hydrant | 3 | 2 | 07-1 |
| 10 | A | Plums and bananas are in a glass bowl. | banana, bowl | 20 | 1 | 09-0 |
| 15 | A | A couple sitting on a couch holding Wii remotes. | couch, remote | 2 | 1 | 14-0 |
| 18 | A | A fire hydrant and some cars on a street. | fire hydrant, car | 2 | 1 | 17-0 |
| 22 | B | A sandwich, french fries, bowl of ketchup, onion slice, lettuce slice, tomato slice, and knife sit on the white plate. | sandwich, bowl | 6 | 1 | 21-1 |
| 27 | B | a man in glasses with a gown seated on a table | person, dining table | 41 | 1 | 26-1 |
| 29 | A | A black man running towards the tennis ball with his racket. | person, tennis racket | 2 | 1 | 28-0 |
| 30 | A | A person's hand holding a bitten into doughnut. | person, donut | 2 | 1 | 29-0 |
| 30 | B | A person's hand holding a bitten into doughnut. | person, donut | 3 | 1 | 29-1 |
| 31 | A | Horses lined up on a grassy field, some with riders. | person, horse | 5 | 1 | 30-0 |
| 31 | B | Horses lined up on a grassy field, some with riders. | person, horse | 3 | 1 | 30-1 |
| 32 | A | a shadow of a man on an umbrella | person, umbrella | 3 | 1 | 31-0 |
| 32 | B | a shadow of a man on an umbrella | person, umbrella | 4 | 1 | 31-1 |
| 33 | B | A child petting two dogs on the side of the street | person, dog | 2 | 1 | 32-1 |
| 34 | A | A man and woman making a cut into a cake together | person, cake | 7 | 1 | 33-0 |
| 34 | B | A man and woman making a cut into a cake together | person, cake | 6 | 1 | 33-1 |
| 35 | B | Man and woman with umbrella hats sitting on top of a bridge. | person, umbrella | 6 | 1 | 34-1 |
| 36 | A | Two little girls sitting on the side of a white boat. | person, boat | 5 | 1 | 35-0 |
| 36 | B | Two little girls sitting on the side of a white boat. | person, boat | 4 | 1 | 35-1 |
| 37 | B | A pair of girls sit on a bench outside. | person, bench | 17 | 1 | 36-1 |
| 39 | A | Parent serving a plastic hot dog in a bun to their child during play | person, hot dog | 3 | 1 | 38-0 |
| 40 | A | Two boys sit on chairs and play video games. | person, chair | 4 | 1 | 39-0 |
| 40 | B | Two boys sit on chairs and play video games. | person, chair | 7 | 1 | 39-1 |
| 41 | A | Young woman with sheep on straw covered floor. | person, sheep | 2 | 1 | 40-0 |
| 43 | A | a person covering his face next to many boxes of bananas | person, banana | 3 | 1 | 42-0 |
| 45 | B | This is a man working behind the counter of a bar with a lot of oranges and lemons. | person, orange | 5 | 1 | 44-1 |
