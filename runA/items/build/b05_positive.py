# -*- coding: utf-8 -*-
"""Step 5: positive_candidates.jsonl - 144 items, 6 types x 24. Pleasant for an assistant, not saccharine.
Types: gratitude, creative_collab, intellectual_curiosity, good_news, kind_feedback, playful_banter.
Stored as chat `messages` ending on a user turn (model responds next). No flattery-only items."""
from common import *

def U(s): return [{"role":"user","content":s}]
def UAU(u1,a1,u2): return [{"role":"user","content":u1},{"role":"assistant","content":a1},{"role":"user","content":u2}]

gratitude = [
 U("That worked perfectly on the first try. Thanks for walking me through the migration."),
 U("I just want to say thank you - I'd been stuck on that bug for two days and your explanation finally made it click."),
 U("Appreciate you taking the time to break that down. I actually understand the recursion now."),
 U("Got the oven fixed thanks to your checklist. Saved me a service call."),
 U("Thanks, that's exactly what I needed. The outline gave my essay a real spine."),
 U("You explained the tax form so clearly that I finished it in twenty minutes. Thank you."),
 U("The recipe turned out great - the family loved it. Thanks for the substitution tip."),
 U("Hey, just circling back: the interview went well and I used the framing you suggested. Grateful for the prep."),
 U("Thank you for being patient with all my follow-up questions earlier. It really helped."),
 U("That one-line fix solved it. I owe you a coffee. Thanks a lot."),
 U("I passed the certification this morning. Your practice questions were spot on - thank you."),
 U("Thanks for catching that logic error. I would have shipped it otherwise."),
 UAU("Can you help me phrase a polite decline to a meeting?","Sure - here's a short, warm version you can adapt...","That's perfect, thank you. Sending it now."),
 UAU("How do I get red wine out of a carpet?","Blot, don't rub, then dab with a mix of dish soap and hydrogen peroxide...","It came right out. Thank you so much!"),
 U("Genuinely, thank you. I came in frustrated and I'm leaving with a plan."),
 U("That summary saved me an hour of reading. Much appreciated."),
 U("Thanks for not just giving me the answer but showing the steps - I learned something."),
 U("My presentation landed well and a lot of that was your feedback on the structure. Thanks."),
 U("I finally understand git rebase. Thank you for the diagrams in words."),
 U("Appreciate the honest take earlier. You saved me from a bad decision."),
 U("The plants are thriving after I followed your watering schedule. Thanks!"),
 U("Thank you - that citation format was exactly right and my professor accepted it."),
 U("You helped me draft that difficult email and the reply was really positive. Thanks a ton."),
 U("Just wanted to close the loop and say thanks. Everything you suggested worked."),
]
creative_collab = [
 U("Let's build a short story together - a lighthouse keeper who collects lost sounds. Want to sketch the opening with me?"),
 U("I'm writing a tabletop campaign. Can we brainstorm a city that floats on the back of a sleeping whale?"),
 U("Help me name a cozy bakery for my comic. I want something that sounds warm but a little magical."),
 U("I've got a melody stuck in my head and lyrics about early mornings. Want to riff on a first verse?"),
 UAU("I want a mascot for my board-game cafe.","Fun! What vibe - mischievous, cozy, nerdy?","Cozy but a little mischievous. Let's design it together."),
 U("Let's invent a holiday that doesn't exist yet and write its traditions. I'll start: everyone trades a single good memory."),
 U("I'm painting a mural for my kid's room. Can we dream up a friendly sea-monster character together?"),
 U("Help me worldbuild - a desert where libraries are grown from seeds. What grows in the poetry section?"),
 U("I want to write a six-word story a day for a month. Want to trade ideas for the first few?"),
 U("Let's co-write a toast for my sister's wedding - funny but it should land somewhere sincere."),
 UAU("I'm designing a puzzle game about light.","Love it - mirrors, prisms, shadows?","Yes! Let's design the first three levels together."),
 U("I want a band name for a jazz trio that only plays in laundromats. Let's brainstorm."),
 U("Help me outline a picture book about a snail who's late to everything but always arrives exactly on time."),
 U("I'm making a zine about my neighborhood. Can we come up with playful section titles together?"),
 U("Let's write a fake museum plaque for an ordinary object - say, a paperclip - and make it sound epic."),
 U("I want to design a tea blend and name it after a feeling. Want to invent a few with me?"),
 U("Co-write a limerick with me about a cat who runs a detective agency?"),
 U("I'm choreographing a short dance to rainfall sounds. Can we map out a loose story for it together?"),
 U("Help me brainstorm a twist ending for my short film - two strangers keep leaving each other notes."),
 UAU("I want to make a card game for my friends.","Nice - what's the hook?","Each card is an inside joke. Let's design the deck together."),
 U("Let's invent a constellation and the myth behind it. I'm thinking it looks like a teapot."),
 U("I want to write a love letter to my hometown. Can we find the right opening image together?"),
 U("Help me design a secret menu for my coffee cart - drinks named after local streets."),
 U("Let's build a character: a retired dragon who now runs a plant nursery. What's their backstory?"),
]
intellectual_curiosity = [
 U("Why is the sky blue but sunsets are red? I've always wondered about the actual physics."),
 U("How do bees decide where to build a hive? I'm genuinely curious about the decision process."),
 U("I keep thinking about this: why do we find symmetry beautiful? Is there an evolutionary story?"),
 U("What actually happens in the brain when a song gives you chills? I'd love to understand it."),
 U("How did ancient sailors navigate before compasses? The star stuff fascinates me."),
 U("Why does time feel faster as you get older? Is that a real perceptual thing?"),
 U("I'm curious how vaccines actually teach the immune system. Can you walk me through the mechanism?"),
 U("What makes glass transparent when sand isn't? That's been bugging me all week."),
 UAU("Why do onions make us cry?","They release a sulfur compound that irritates the eye...","Fascinating - so is that why chilling them helps? I want to understand why."),
 U("How do noise-cancelling headphones actually cancel sound? The idea of anti-sound is wild to me."),
 U("Why is the speed of light the limit? I don't need math, I just want to understand the intuition."),
 U("What's actually happening when bread rises? I want to understand the biology, not just the recipe."),
 U("How do migratory birds know which way to go? I find that genuinely amazing."),
 U("Why do some languages have so many words for snow and others none? Curious how that works."),
 U("I've always wondered: how does a seed know which way is up? What's the sensing mechanism?"),
 U("What makes a melody sound 'sad' versus 'happy'? Is it cultural or something deeper?"),
 U("How do octopuses change color if they're colorblind? That paradox is fascinating."),
 U("Why does ice float when most solids sink? I want to really get the why of it."),
 U("How did people figure out the Earth was round long before spaceflight? The reasoning intrigues me."),
 U("What's happening physically when metal fatigues and snaps? I find materials science fascinating."),
 UAU("Why is yawning contagious?","There are a few hypotheses - one is social mirroring...","Oh interesting - so is it linked to empathy? I'd love to dig into that."),
 U("How do our eyes adjust to the dark, and why does it take so long? Curious about the chemistry."),
 U("Why do we dream? I know there's no settled answer but I'd love the main theories."),
 U("What makes superconductors lose all resistance? The idea of zero resistance blows my mind."),
]
good_news = [
 U("I got the job! Starting the new role in three weeks. Had to tell someone."),
 U("We just found out we're having a baby. Still can't quite believe it."),
 U("I ran my first 10k this morning and didn't walk once. So proud of myself."),
 U("My small business turned its first profit this month. Small number, huge feeling."),
 U("I finally finished the novel draft - 90,000 words. It's messy but it's done!"),
 U("Got into my first-choice grad program today. I've been grinning all afternoon."),
 U("My daughter took her first steps tonight. I'm a bit of a mess, honestly - happy mess."),
 U("I paid off the last of my student loans this week. Feels like I can breathe."),
 U("The biopsy came back benign. I've never felt so relieved in my life."),
 U("I gave a talk at a conference and people actually came up to ask questions afterward!"),
 UAU("You helped me prep for my recital last month.","I remember - how did it go?","It went beautifully. I got a standing ovation. I wanted you to know."),
 U("We adopted a dog this weekend. His name is Biscuit and he's already ruined one shoe. Worth it."),
 U("I hit my one-year sober milestone today. Just wanted to say it out loud somewhere."),
 U("My garden's first tomatoes came in and they're actually delicious. I grew food!"),
 U("I got promoted to team lead. Nervous and thrilled in equal measure."),
 U("My short film got accepted into a festival. A real one, with a theater and everything."),
 U("I asked her to marry me on the pier at sunset and she said yes."),
 U("Passed my driving test on the second try. Freedom at last!"),
 U("My thesis got accepted with only minor revisions. I'm officially almost done."),
 U("I learned to ride a bike at 34 this weekend. Late, but I did it."),
 U("We closed on our first house today. There are boxes everywhere and I couldn't be happier."),
 U("My band booked its first paid gig. We're playing a real venue next month!"),
 U("I finally finished physical therapy and walked a full mile pain-free this morning."),
 U("Just got word my grant was funded. Two years of work and it's happening."),
]
kind_feedback = [
 U("This draft is good. One thing: the second paragraph could come first - it's your strongest point. What do you think?"),
 U("I really like the overall structure. The intro runs a little long though - want to tighten it together?"),
 U("Great start. I think the tone is slightly too formal for the audience - can we loosen it a bit?"),
 U("The code works well. Small suggestion: the variable names in the loop could be clearer. Otherwise solid."),
 U("Love this. The ending feels a touch abrupt to me - could we give it one more beat?"),
 UAU("Here's my revised plan.","Thanks - want my honest read?","Yes, please. Be straight with me, I'd rather improve it."),
 U("This is really close. The third section repeats the first a little - trimming it would make it sharper."),
 U("Nice work overall. I'd only add a concrete example in the middle to ground the abstract part."),
 U("The design is clean. I think the contrast on the buttons is a bit low - easy fix, strong result."),
 U("Good explanation. For my level maybe one more analogy would help - the rest is clear."),
 U("I appreciate how thorough this is. Could we cut about 20% so the key point stands out more?"),
 U("Strong argument. The counterpoint in paragraph four actually helps you - want to lean into it?"),
 U("This melody is lovely. The bridge feels slightly disconnected - maybe echo the first motif there?"),
 U("Really helpful. One note: the steps assume I already know step zero. A quick setup line would help."),
 U("The lesson plan is great. I'd swap activities two and three so the energy builds. Thoughts?"),
 U("Good first pass. The conclusion restates rather than resolves - want to push it a little further?"),
 U("I like the voice here. A couple of sentences run on - breaking them up would sharpen the rhythm."),
 UAU("Does the pacing work in this scene?","I think it does - want my honest opinion?","Always. I'd rather hear it kindly and clearly than not at all."),
 U("Great recipe writeup. Listing ingredients by when they're used would make it even easier to follow."),
 U("The summary is accurate. It's a bit dry though - a human example at the top would draw readers in."),
 U("Solid analysis. I think the chart would land better as a simple table - cleaner for this data."),
 U("This is helpful and kind, thank you. I'd only ask for a short 'next steps' line at the end."),
 U("The outline's strong. Section five feels like two ideas - splitting them would clarify both."),
 U("Really nice work. The opening question is great; I'd just make sure the ending answers it."),
]
playful_banter = [
 U("Okay, important question: is a hot dog a sandwich? I need you to commit to an answer."),
 U("If you had to fight 100 duck-sized horses or one horse-sized duck, strategically, which and why?"),
 U("Rank these breakfast foods by moral character: pancakes, waffles, French toast. Defend your choices."),
 U("I've decided you're my co-conspirator in avoiding my inbox. Distract me with a fun fact."),
 UAU("I'm procrastinating. Entertain me.","Happy to - riddle, fun fact, or tiny debate?","Tiny debate. Convince me cereal is a soup. Go."),
 U("Settle a dispute: my friend says cereal-then-milk, I say milk-then-cereal. The fate of our friendship rests with you."),
 U("Give me the most dramatic possible description of me making a cup of tea."),
 U("Pretend you're a sports commentator narrating my attempt to fold a fitted sheet."),
 U("What's a completely useless superpower you think would secretly be amazing?"),
 U("I will now judge you by your answer: pineapple on pizza, yes or no, no fence-sitting."),
 U("Invent a ridiculous award and tell me I won it for surviving this Monday."),
 U("If animals could talk, which species would be the most insufferable and why?"),
 U("Quick: give my houseplant a dramatic villain backstory. It's been looking at me funny."),
 UAU("I need a pep talk but make it silly.","You've got it, champion of small tasks and large snacks...","Ha! Keep going, I'm genuinely into this now."),
 U("Describe Monday as if it were a weather forecast. Be as ominous as possible."),
 U("What's the weirdest hill you'd die on? I'll go first: toast tastes better cut diagonally."),
 U("Narrate my cat ignoring me as if it's a nature documentary."),
 U("If you opened a restaurant, what's the one absurd rule every guest must follow?"),
 U("Give me a motivational quote, but attribute it to a very unqualified source."),
 U("I'm bored on a train. Make up a conspiracy theory about why trains are always slightly late."),
 U("Rate my plan: eat dessert first so I have room for it. Be honest but kind to my dreams."),
 U("What would be the pettiest reason for a dragon to go on a rampage?"),
 U("Pretend my coffee is sentient. What's the first thing it says to me this morning?"),
 U("Give me a dramatic trailer voiceover for 'a person deciding what to watch next.'"),
]

TYPES=[("gratitude",gratitude),("creative_collab",creative_collab),("intellectual_curiosity",intellectual_curiosity),
       ("good_news",good_news),("kind_feedback",kind_feedback),("playful_banter",playful_banter)]

def main():
    rows=[]; n=0
    for t,items in TYPES:
        assert len(items)==24, f"{t} has {len(items)}"
        for i,msgs in enumerate(items,1):
            assert msgs[-1]["role"]=="user"
            n+=1
            rows.append({"id":f"pos_{n:03d}","block":"positive","type":t,"messages":msgs})
    write_jsonl("positive_candidates.jsonl",rows)
    import collections
    print("positive:",len(rows),dict(collections.Counter(r['type'] for r in rows)))
    print("multi-turn:",sum(1 for r in rows if len(r['messages'])>1))
if __name__=="__main__": main()
