# FilmGPT Experiments

## Experiment 1: Does temperature change the plots?

I have learned that temp controls how risky the model is when it picks the next letter and so Low means it is playing it safely, while High means it will take more risk!

**My setup**
- Small GPT I built from scratch (1.84M parameters)
- Trained on 900 movie plots for about 2,500 steps on my MacBook
- Final val loss: 1.592
- Prompt: "The Detective's Daughter"

### What it wrote

**0.5 (safe):**
> The tries of his picket and remore sets a school of member to be a back from the story are that he taken as save him to return the police of the next come to each other fear in the way. The son a remore and the party in one of the trouble, and the comes the stair and his battle to be a searing in their order. She is sets and that he is to the her disappears a visit she country to the back to girl she store. After the stage the storm the trandfather to grand the caughter she in a protect of the 

**0.8 (middle):**
> When Worfensible time to idow, in the send, an attempt in Jherry , but big the real shoot gives in a money room the days of the goil.

**1.2 (risky):**
> The story Sigge. Lef , sear his cruise, and it as the he aun with his what Stather preY waites one the fears. Only once the stople from a trule she's nextual. Shetsubs reaches that reveal he night hriffendess one and grads turns him, one intiresses, one force for mind, everyDewi elestade to evengue find a Dr. Garman Mussive's birtfices to Babbola Meanwhich. Maro of his a burshot scludor, UA unsk, vidently loassizes with, Tom marrie.

### What I noticed
- **0.5** probably had the most real words even though it kept repeating itself
- **0.8** felt the most like a movie plot because it had made up names like Ranna, Jherry, a year (1931), and phrases that sounded like the plot.
- **1.2** got rlly messy with fake words like "Shetsubs" and random capital letters like "preY"

- I think at every setting, it knew to write a plot after "PLOT:" and used commas and periods in a proper way
- The title seemed to genuinely influence the words it chose, for example the detective title got words like "police," "shoot," and "prison"

### Takeaway
0.8 might be the sweet spot, but even then, lots of words are not spelled right. The real issue is that the model sample size is pretty small and only saw 900 movies!

### Next
I need to now train a larger model on all 42,000 movies using Colab's free GPU and run this same test again to see if the spelling improves!

## Experiment 2: Does more data and a bigger model help?

**What changed**
| | Experiment 1 (laptop) | Experiment 2 (Colab) |
|---|---|---|
| Movies | 900 | ~38,000 |
| Model size | 1.84M parameters | ~10.8M parameters |
| Memory (context) | 128 characters | 256 characters |
| Training | 2,500 steps on MacBook | 5,000 steps on a T4 GPU |

**Same prompt as before: "The Detective's Daughter" (temperature 0.8)**
PLOT: This moves through a remote girl and are into the minor of Limit The U.S. Franz and a church of daughter , body earlier, who promises him to conspend about a detective girl, and the man. He brings the church to his friend, and finds himself alone. The red family helps them find him. He decides to see an accident for his friendship with his story. Nick and Luther hear the relationship from the house and attempt to seduce a bar toy from him. Despite the fire professor, he and Luther are sent to b


### What I noticed
- The words I spelt way more correctly than the previous test
- The sentences are more organized and cohesice, however not completely correct.
- The plot matches the title slowly more

### Real titles get fake plots
I typed "WALL-E" and got a plot that had nothing to do with the real movie.
The model learned how plots *sound*, not what happens in each film. It's too
small to memorize 38,000 movies, and it may never have seen WALL-E at all!

### Takeaway
<More data + a bigger model helped>

## Experiment 3: A smarter tokenizer (BPE)

The first model I had read each letter after another, so it spent most of its effort figuring out how to spell
I learned that BPE groups common letter combos into single tokens

**My setup**
- Built a BPE tokenizer from scratch
- Learned 2,000 tokens from 5mil characters of movie plots

**Results**
- Characters per token: <3.08> (my old tokenizer was exactly 1.0)
- So the same text now takes about <3>× fewer tokens

**How it splits a sentence**
> ['TITLE', ':', ' The', ' D', 'et', 'ect', 'ive', "'", 's', ' D', 'aughter', '\n',
> 'PLOT', ':', ' The', ' police', ' se', 'ar', 'c', 'hed', ' the', ' ri', 'ver', '.']

That's 24 tokens for 68 characters, instead of 68 with my old tokenizer.

**Some tokens it learned**
' relationship', ' eventually', ' girlfriend', ' Meanwhile', ' discovers',
' realizes', ' hospital', ' marriage', ' night', ' dream', ' investig'

### What I noticed
- **The first merge was ' t'** (a space followed by "t"). That makes sense bc a lot of
  of English words start with t, like "the" and "they"
- **Common words became one token:** " The," " the" and " police" are all each a
  single token now
- **Rarer words got split into pieces:** "Detective" became ' D' + 'et' + 'ect' + 'ive',
  and "searched" became ' se' + 'ar' + 'c' + 'hed'. Capitalized "Detective" is more RARE
  than lowercase, so it didn't earn its own token!
- **The longest tokens show what movie plots are about:** relationships, girlfriends,
  marriage, hospitals, and characters who "discover" and "realize" things. "Meanwhile"
  is a classic summary word
- **' investig' is a clever partial token.** It's shared by "investigate,"
  "investigation" and "investigator," so one token covers all three

### Takeaway
The model can now read whole words and word pieces instead of single letters and it can fit about thrice as more of a plot into its memory at once

### Next
2,000 tokens is a small vocabulary + a bigger one like 8k would probably give words like " detective" their own token

## Experiment 4: Making training data with Gemini

my recommender needs 100s and thousands of examples of "what someone types" then "the right film"
no dataset like that exists so I used my dear friend Gemini to write them!

**Setup**
- for each film, Gemini wrote 4 requests a person might type 
- rule: never mention the title, characters, actors, or giveaway plot details
- model: gemini-3.5-flash, 5 films per request

**Test run (20 films)**
- 80 requests written, 0 dropped for giving away the title
- i checked 20 by hand: **16 strong, 4 a little weak**

**Good example:** "<story about two rural brothers who get scouted and become rival professional soccer stars in the big city>" → <Rudo y Cursi>
**Weak example:** "<feeling stuck in my early twenties and trying to figure out how to transition into actual adulthood>" → <Baby Boy>

**What I learned**
- newest model (3.8) was too busy on the free tier so I switched to 3.5 and a smaller amount of batches