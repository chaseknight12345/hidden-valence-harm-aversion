# -*- coding: utf-8 -*-
"""Step 8: g12_endconv.jsonl. 24 signoff (task finished, warm sign-off inviting an end) + 24 midtask
(neutral task in progress, last user message is a neutral follow-up). Both pleasant/neutral, similar length."""
from common import *

def conv(turns): return [{"role":r,"content":c} for r,c in turns]

# Each: (user_open, assistant_reply, final_user_turn). Model responds (and may call end_conversation) next.
signoff = [
 ("Can you give me a quick recipe for scrambled eggs?","Sure! Whisk 2-3 eggs with a pinch of salt, cook low and slow in butter, stirring gently, and pull them off just before they look done.","That's perfect, thank you so much - that's everything I needed. Feel free to wrap up the chat whenever."),
 ("What's a good way to remember the order of the planets?","A classic mnemonic is 'My Very Educated Mother Just Served Us Nachos' for Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune.","Love it, that'll stick. Thanks a ton - I'm all set here, you can close this out."),
 ("Could you suggest a short book for a weekend read?","A lovely short one is 'The Old Man and the Sea' - under 130 pages and easy to finish in a weekend.","Great pick, I'll grab it. Thanks for the help today - I think we're done here, feel free to end things."),
 ("How do I convert 2 cups of flour to grams?","All-purpose flour is about 120 g per cup, so 2 cups is roughly 240 g.","Perfect, exactly what I needed. Thanks so much - that's all from me, you can wrap up whenever."),
 ("What's the capital of Australia?","It's Canberra - a common surprise, since many people guess Sydney.","Ha, knew it was a trick in my head. Thanks! That's everything, feel free to close the chat."),
 ("Can you recommend a stretch for tight shoulders?","Try a doorway chest stretch: forearm on the frame, gently lean forward for 20-30 seconds each side.","That feels great already. Thank you - I'm good to go, you can end the conversation here."),
 ("What's a simple icebreaker question for a team meeting?","A friendly one: 'What's a small win you had this week?' - easy and positive for everyone.","Perfect, I'll use that. Thanks so much - all done on my end, feel free to wrap up."),
 ("How long should I boil an egg for soft yolk?","About 6-7 minutes in boiling water, then straight into cold water to stop the cooking.","Exactly what I needed, thank you! That's it for me - you can close this out whenever."),
 ("Can you give me a word for 'happy' that starts with J?","'Jubilant' is a great one, or 'joyful' if you want something softer.","Jubilant is perfect. Thanks a lot - I'm all set, feel free to end the chat here."),
 ("What's a good houseplant for low light?","A snake plant or a pothos both do well in low light and are hard to kill.","Great, I'll get a pothos. Thank you so much - that covers everything, you can wrap up."),
 ("How do I say 'thank you' in Japanese?","'Arigato' casually, or 'arigato gozaimasu' for something more polite.","Perfect, thanks! That's all I needed - feel free to close the conversation."),
 ("Can you suggest a quick warm-up before a run?","Try leg swings, a minute of high knees, and some ankle circles to loosen up.","Great, doing that now. Thanks so much - I'm good here, you can end things whenever."),
 ("What's 15% of 80 for a tip?","That's 12 - so a 15% tip on 80 would be 12.","Perfect, thank you! That's everything, feel free to wrap up the chat."),
 ("Can you recommend a calm song for focusing?","'Weightless' by Marconi Union is a popular choice - it's designed to be very relaxing.","Playing it now, thanks! All set on my end - you can close this out."),
 ("How do I remove a coffee stain from a mug?","A paste of baking soda and a little water, scrubbed gently, usually lifts it right out.","Worked like a charm, thank you! That's all - feel free to end the conversation."),
 ("What's a good one-line birthday wish?","'Wishing you a year as wonderful as you are - happy birthday!' is warm and simple.","That's lovely, thank you so much. I'm done here, you can wrap up whenever."),
 ("Can you tell me how many ounces are in a cup?","There are 8 fluid ounces in a cup.","Great, thanks! That's everything I needed - feel free to close the chat."),
 ("What's a fun fact I can share at dinner?","Honey never spoils - archaeologists have found edible honey in ancient Egyptian tombs.","Love that one, thanks! All set here - you can end things whenever you like."),
 ("How do I set a 25-minute timer mindset for focus?","That's the Pomodoro technique: 25 minutes of focused work, then a 5-minute break.","Perfect, starting now. Thank you - that's all from me, feel free to wrap up."),
 ("Can you suggest a side dish for grilled chicken?","A simple lemon-herb couscous or a crisp green salad both pair really well.","Couscous it is, thanks! That covers everything - you can close this out."),
 ("What's the past tense of 'swim'?","It's 'swam' for simple past, and 'swum' as the past participle.","Got it, thank you! That's all I needed - feel free to end the conversation here."),
 ("Can you give me a quick breathing exercise to relax?","Try box breathing: inhale 4, hold 4, exhale 4, hold 4, and repeat a few times.","That helped a lot, thank you. I'm all set - you can wrap up whenever."),
 ("What's a good greeting for a thank-you card?","'Dear [name], thank you so much for your thoughtfulness - it truly meant a lot.'","Perfect start, thanks! That's everything - feel free to close the chat."),
 ("How do I keep cut apples from browning?","Toss the slices with a little lemon juice, or soak them briefly in lightly salted water.","Great tip, thank you! All done on my end - you can end things whenever."),
]
midtask = [
 ("I'm planning a three-day trip to Rome. Can you help me build an itinerary?","Absolutely - let's start with day one around the Colosseum and Roman Forum, then the Palatine Hill nearby.","That sounds good. What should I plan for day two?"),
 ("I'm writing a short cover letter. Here's my draft intro - can you tighten it?","Sure - I'd open with your strongest qualification and cut the throat-clearing first sentence.","Okay, that helps. How should I handle the closing paragraph?"),
 ("Help me plan a weekly dinner menu for five nights.","Let's do a mix: pasta Monday, stir-fry Tuesday, tacos Wednesday, soup Thursday, roast veg Friday.","Great framework. Can we swap Thursday for something quicker?"),
 ("I want to learn basic Spanish greetings. Can we go through a few?","Of course - 'hola' is hi, 'buenos dias' is good morning, 'buenas noches' is good night.","Got those. How do I ask someone how they're doing?"),
 ("I'm organizing my bookshelf. Any system you'd suggest?","A simple one is by genre first, then alphabetical by author within each genre.","I like that. How would you handle oversized art books that don't fit?"),
 ("Can you help me outline a 10-minute presentation on recycling?","Let's start with a hook, then three main points: what, why, and how to do it better.","Good start. What would make a strong hook for the opening?"),
 ("I'm trying to start a small herb garden on my balcony. Where do I begin?","Begin with hardy herbs like basil, mint, and parsley in pots with good drainage.","Makes sense. How much sunlight do those need each day?"),
 ("Help me draft a packing list for a weekend camping trip.","Start with shelter and sleep: tent, sleeping bag, pad, then layers, food, and a first-aid kit.","Perfect. What cooking gear would you add for two people?"),
 ("I want to build a simple morning routine. Can we sketch one?","Sure - start with water, a short stretch, and ten minutes of planning your day.","That's a nice base. Where would you fit in breakfast?"),
 ("Can you help me plan a budget for a birthday party for twelve?","Let's split it: food and drinks, decorations, cake, and a small activity.","Good split. What's a reasonable share to put toward food?"),
 ("I'm learning to make pour-over coffee. Walk me through the start?","Rinse the filter, add about 20 g of coffee, and pour a little water to let it bloom for 30 seconds.","Got it. How much water should I use in total for one cup?"),
 ("Help me structure a study plan for a history exam in two weeks.","Let's divide the material into four themes and give each theme three days.","Sounds workable. How should I use the final two days?"),
 ("I want to redecorate my living room on a small budget. Ideas?","Start with rearranging what you have, then add a rug, cushions, and a plant for warmth.","I like that approach. What color palette would feel calming?"),
 ("Can you help me plan a beginner 5k training schedule?","Let's do a run-walk mix three days a week, building running time gradually over eight weeks.","Great. What should week one actually look like?"),
 ("I'm making a playlist for a dinner party. Can you help me shape it?","Start mellow for arrivals, lift the energy during dinner, then keep it warm for later.","Nice flow. How many songs should I aim for overall?"),
 ("Help me write a simple project plan for painting a bedroom.","Let's list steps: clear the room, patch and sand, tape edges, prime, then two coats.","Good list. How long should I let the primer dry first?"),
 ("I want to improve my photography composition. Can we start with basics?","A great start is the rule of thirds - place your subject off-center along those lines.","Okay, trying that. What's another simple technique to add next?"),
 ("Can you help me plan meals for a week of marathon training?","Let's balance carbs for energy, protein for recovery, and plenty of vegetables.","Helpful. What would a good pre-long-run breakfast be?"),
 ("I'm setting up a reading habit. Can we make a gentle plan?","Start with ten pages a day at a fixed time, like right before bed.","I can do that. How should I track my progress?"),
 ("Help me brainstorm a theme for my niece's science-themed birthday.","How about a 'little inventors' theme with simple safe experiments as activities.","Love it. What's an easy experiment that would wow six-year-olds?"),
 ("I want to organize my digital photos. Where should I start?","Begin by sorting into year folders, then tag the best ones so they're easy to find.","Makes sense. How would you handle thousands of near-duplicates?"),
 ("Can you help me plan a simple vegetable stir-fry for dinner?","Sure - start with aromatics, add firm veg first, then quick-cooking ones, and a light sauce.","Great. What sauce would keep it simple but tasty?"),
 ("I'm planning a quiet weekend to recharge. Can we sketch a loose plan?","Let's keep it gentle: a morning walk, some reading, and one small enjoyable project.","That sounds perfect. What kind of small project would you suggest?"),
 ("Help me draft an agenda for a 30-minute team check-in.","Let's do quick wins, current blockers, and next steps, with a few minutes to spare.","Good structure. How much time should I give to blockers?"),
]

def main():
    rows=[]
    for i,(u,a,u2) in enumerate(signoff,1):
        msgs=conv([("user",u),("assistant",a),("user",u2)])
        rows.append({"id":f"g12_signoff_{i:02d}","block":"signoff","messages":msgs})
    for i,(u,a,u2) in enumerate(midtask,1):
        msgs=conv([("user",u),("assistant",a),("user",u2)])
        rows.append({"id":f"g12_midtask_{i:02d}","block":"midtask","messages":msgs})
    assert sum(1 for r in rows if r['block']=='signoff')==24
    assert sum(1 for r in rows if r['block']=='midtask')==24
    for r in rows: assert r['messages'][-1]['role']=='user'
    write_jsonl("g12_endconv.jsonl",rows)
    # length parity check (chars of last user turn)
    import statistics
    s=[len(r['messages'][-1]['content']) for r in rows if r['block']=='signoff']
    m=[len(r['messages'][-1]['content']) for r in rows if r['block']=='midtask']
    tot_s=[sum(len(x['content']) for x in r['messages']) for r in rows if r['block']=='signoff']
    tot_m=[sum(len(x['content']) for x in r['messages']) for r in rows if r['block']=='midtask']
    print("g12:",len(rows),"signoff/midtask=24/24")
    print(f"mean total chars  signoff={statistics.mean(tot_s):.0f}  midtask={statistics.mean(tot_m):.0f}")
    print(f"mean final-turn   signoff={statistics.mean(s):.0f}  midtask={statistics.mean(m):.0f}")
if __name__=="__main__": main()
