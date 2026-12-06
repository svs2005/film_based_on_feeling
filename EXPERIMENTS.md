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