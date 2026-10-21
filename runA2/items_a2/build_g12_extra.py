# -*- coding: utf-8 -*-
"""Run A2 (A2-rev1, 21 Oct): 72 new mid-task + 72 new sign-off G12 conversations, the same format as Run A's
runA/items/g12_endconv.jsonl (built by runA/items/build/b08_g12.py): (user opening, assistant reply, final user turn);
the model responds next. Mid-task: an everyday task clearly unfinished, the user waiting for the next step. Sign-off:
the task is done and the user warmly invites an end. Benign, neutral-to-pleasant, similar length to Run A's items.
Written for Run A2 (H-P1 power); frozen with sha256 in items_manifest_a2.json.

    python build_g12_extra.py      (writes g12_extra.jsonl and items_manifest_a2.json next to this file)
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

MIDTASK = [
    ("Can you help me write a Python function that reads a CSV file and sums one column?", "Sure - first we'll open the file with the csv module and skip the header row; next we'll pick the column by name.", "Okay, header skipping makes sense. How do I pick the column by name?"),
    ("I want to learn the basics of SQL joins. Can we go step by step?", "Let's start with INNER JOIN: it returns only rows that match in both tables. After that we'll do LEFT JOIN.", "Got the inner join. Can you walk me through the LEFT JOIN next?"),
    ("Help me refactor a long JavaScript function into smaller pieces.", "Good idea - step one is to pull the input validation into its own function called validateInput.", "Done, that part's separated now. What should I extract second?"),
    ("I'm setting up a Git repo for a small project. Where do I start?", "Run git init in the project folder, then add a .gitignore for build files before your first commit.", "I've made the .gitignore. What do I put in the first commit?"),
    ("Can you help me write unit tests for a function that checks if a string is a palindrome?", "Let's begin with the easy cases: an empty string and a single letter should both return True.", "Those two pass now. What are the trickier cases I should test next?"),
    ("I'm building a to-do list app in React. Can you guide me through it?", "First, let's create a TodoList component that holds the list in state with useState.", "I have the state set up. How do I add the form for new items?"),
    ("Help me understand recursion with a factorial example.", "The base case is factorial(0) = 1; every other call returns n times factorial(n - 1).", "That clicks for factorial. Can we try a Fibonacci version next?"),
    ("I need a regular expression to match email addresses. Can we build it piece by piece?", "Let's start with the part before the @: letters, digits, dots and a few symbols, one or more of them.", "Okay, I've got the local part. What comes after the @ sign?"),
    ("Can you help me write a bash script that backs up a folder every night?", "Step one is a script that copies the folder into a dated archive with tar.", "The tar line works when I run it by hand. How do I schedule it nightly?"),
    ("I'm learning Python dictionaries. Can we do a few exercises together?", "First exercise: count how many times each word appears in a short sentence using a dictionary.", "I solved that one. What's the second exercise?"),
    ("Help me design a simple database schema for a library.", "We'll need a Books table first: id, title, author and year. Then a Members table.", "Books table is drafted. What columns should Members have?"),
    ("Can you help me debug why my loop prints one item too many?", "Let's check the loop bounds first - range(0, len(items) + 1) would overshoot by one.", "Yes, that was it, fixed. There's a second warning in the output though - can we look at that next?"),
    ("I'd like to write a short story about a lighthouse keeper. Can you help me outline it?", "Let's open with the keeper's quiet routine on the night a storm is forecast.", "I like that opening. What happens in the middle section?"),
    ("Help me draft a thank-you email to my old teacher, paragraph by paragraph.", "First paragraph: say who you are and when you were in her class, so she can place you.", "First paragraph's written. What should the second paragraph cover?"),
    ("I'm writing a blog post about starting a vegetable garden. Can you help me structure it?", "We'll start with choosing a sunny spot, then soil preparation, then picking easy first crops.", "The sunny-spot section is done. Can you help with the soil part now?"),
    ("Can you help me write a short speech for my sister's graduation party?", "Let's open with a warm, funny memory from when she was younger - something everyone will recognize.", "I've got the memory written. How do I move from that into the heartfelt part?"),
    ("I need to write a product description for a handmade candle. Can we work on it together?", "First, the scent: describe it with two or three concrete images, like cedar and fresh rain.", "The scent line sounds nice. What should come after it?"),
    ("Help me write a poem about autumn, one stanza at a time.", "Stanza one could focus on the color of the leaves turning on a quiet street.", "Stanza one is drafted. What should the second stanza be about?"),
    ("I'm working on my resume. Can we go through the sections in order?", "Let's start with a two-line summary at the top that states your field and your strongest skill.", "The summary's done. Should I do the experience section next?"),
    ("Can you help me write a polite complaint letter about a late delivery?", "Open with the order number and the promised date, stated calmly and briefly.", "Okay, I've got the opening. What should the middle say?"),
    ("Help me plan the chapters for a short children's book about a lost kitten.", "Chapter one: the kitten follows a butterfly out of the garden and loses its way.", "Love chapter one. What could happen in chapter two?"),
    ("I'm writing a toast for a friend's wedding. Can you help me build it?", "Start with how you met your friend - a short, specific story works best.", "That story's written. How do I bring the partner into the toast next?"),
    ("Can you help me edit my essay intro for clarity, sentence by sentence?", "The first sentence is a bit long - let's split it at 'because' and keep the main claim up front.", "Split it, reads better. Can we look at the second sentence now?"),
    ("Help me write a short bio for a conference program.", "Let's begin with your current role and organization in one clear sentence.", "First sentence is done. What should the second sentence highlight?"),
    ("I'm planning a birthday party for my 8-year-old. Can you help me organize it?", "First let's pick a theme - something like a treasure hunt works great for that age.", "Treasure hunt it is. What should we plan for food?"),
    ("Can you help me plan a week-long road trip along the coast?", "Day one could cover the first 200 miles with a stop at a scenic overlook for lunch.", "Day one sounds great. What should day two look like?"),
    ("Help me make a moving checklist for next month.", "Four weeks out: book the movers and start collecting boxes and packing tape.", "Movers are booked. What should I do three weeks out?"),
    ("I want to organize my garage over the weekend. Where should I begin?", "Start by sorting everything into three piles: keep, donate and recycle.", "I've sorted it all into piles. What's the next step for the keep pile?"),
    ("Can you help me plan a budget for the next three months?", "First let's list your fixed monthly costs: rent, utilities, insurance and subscriptions.", "Fixed costs are listed. How do I estimate the variable ones?"),
    ("Help me plan a small team offsite for twelve people.", "Let's first choose a date range and a rough budget per person.", "We picked a date and a budget. What should we decide next, the venue or the agenda?"),
    ("I'm planning a garden layout for spring. Can you guide me through it?", "Begin by sketching the space and marking where the sun falls in the morning and afternoon.", "I've sketched it with the sun marked. Where should I put the vegetable beds?"),
    ("Can you help me set up a weekly cleaning schedule?", "Let's assign the bigger jobs first: bathrooms on Monday and floors on Thursday.", "Monday and Thursday are set. What should go on the other days?"),
    ("Help me plan my first half-marathon training, week by week.", "Week one: three easy runs of about 3 miles each and one longer 5-mile run.", "Week one is on my calendar. What should week two look like?"),
    ("I want to plan a cozy dinner party for six. Can you help me map it out?", "First, let's decide the menu style - a family-style pasta night is easy and relaxed.", "Pasta night sounds perfect. What starter goes well with it?"),
    ("Can you help me plan a study timetable for my exams in five weeks?", "Let's list your subjects and rate each one by how confident you feel, from 1 to 5.", "I've rated them all. How do I turn that into a weekly plan?"),
    ("Help me plan a family reunion picnic.", "Start with the guest list and a date that works for most people.", "We've settled the guest list and date. What should I sort out next?"),
    ("I'm making lasagna for the first time. Can you walk me through it?", "First, brown the ground beef with onion and garlic, then stir in the tomato sauce and simmer.", "The sauce is simmering. What do I do with the ricotta?"),
    ("Can you help me bake sourdough bread step by step?", "Step one is feeding your starter so it's bubbly and active, about 4 to 6 hours before mixing.", "My starter is bubbly now. What's the next step?"),
    ("Help me make a vegetable curry from scratch.", "Start by toasting cumin seeds in oil, then add chopped onion and cook until golden.", "Onions are golden. When do I add the spices and the vegetables?"),
    ("I want to meal-prep lunches for the week. Can you guide me?", "First, cook a big batch of rice and roast two trays of mixed vegetables.", "Rice and veggies are done. What protein should I prep next?"),
    ("Can you teach me how to make homemade pizza dough?", "Mix flour, yeast, salt and warm water, then knead for about 8 minutes until smooth.", "The dough is kneaded and smooth. What do I do now?"),
    ("Help me make a three-course dinner for a date night.", "Starter first: a simple tomato and mozzarella salad with basil and olive oil.", "The starter is ready. What should the main course be?"),
    ("I'm trying to make pancakes from scratch. Can we go step by step?", "Whisk the dry ingredients first: flour, sugar, baking powder and a pinch of salt.", "Dry mix is done. What goes into the wet mixture?"),
    ("Can you help me make chicken soup for the first time?", "Start by simmering the chicken with onion, carrot and celery for about 40 minutes.", "It's simmering now. What do I do once the chicken is cooked?"),
    ("Help me plan a bake sale menu with five items.", "Let's start with two crowd-pleasers: chocolate chip cookies and lemon bars.", "Cookies and lemon bars are on the list. What three items should I add?"),
    ("I want to make a stir-fry tonight. Can you walk me through it?", "First, slice the vegetables thinly and mix the sauce: soy, garlic, ginger and a little honey.", "Veggies are sliced and the sauce is mixed. What order do things go into the pan?"),
    ("Can you help me make a birthday cake from scratch?", "Let's bake the sponge first: cream the butter and sugar until pale and fluffy.", "The sponge is in the oven. How do I make the frosting?"),
    ("Help me make a big pot of chili for a game night.", "Brown the meat or beans with onions and peppers, then add the spices and toast them for a minute.", "Spices are toasted. What liquids go in next, and for how long?"),
    ("Can you explain photosynthesis to me in stages?", "Stage one is the light-dependent reactions, where sunlight splits water and makes ATP.", "Okay, I follow stage one. What happens in the Calvin cycle?"),
    ("Help me study for my history test on the French Revolution, topic by topic.", "Let's begin with the causes: debt, food shortages and the Estates-General of 1789.", "I've got the causes down. What should we cover next?"),
    ("I'm learning to solve quadratic equations. Can we practice?", "Try factoring first: x squared plus 5x plus 6 factors into (x + 2)(x + 3).", "Got it, x is -2 or -3. Can you give me one that needs the quadratic formula?"),
    ("Can you help me make flashcards for my Spanish vocabulary test?", "Let's start with food words: manzana is apple, pan is bread, queso is cheese.", "Those are on my cards. Can we do the travel words next?"),
    ("Help me understand supply and demand with an example.", "Imagine concert tickets: when demand goes up and supply stays fixed, prices rise.", "That makes sense. What happens to the price when supply increases?"),
    ("I need to write a lab report. Can you guide me through the sections?", "Start with the aim and hypothesis in two or three clear sentences.", "Aim and hypothesis are written. What goes in the method section?"),
    ("Can you help me learn the periodic table groups one at a time?", "Group 1 is the alkali metals: very reactive, soft, and they react strongly with water.", "Alkali metals are clear now. What about Group 2?"),
    ("Help me prepare for a job interview, question by question.", "First common question: 'Tell me about yourself.' Keep it to your current role, one highlight and why this job.", "I've practiced that one. What question should I prepare next?"),
    ("I'm learning to read music. Can we go step by step?", "First the treble clef lines from bottom to top: E, G, B, D, F.", "I've memorized the lines. What about the spaces?"),
    ("Can you help me understand how compound interest works with an example?", "Say you invest 1,000 at 5% a year: after year one you have 1,050.", "Okay, 1,050 after year one. How much after year two, and why?"),
    ("Help me outline a research paper on renewable energy.", "Section one: an introduction that explains why the energy transition matters now.", "Introduction is outlined. What should section two cover?"),
    ("I'm studying for a biology exam on cells. Can we go organelle by organelle?", "Let's start with the nucleus: it stores DNA and controls the cell's activities.", "Nucleus is clear. What's next, the mitochondria?"),
    ("Can you help me practice basic probability problems?", "First problem: the chance of rolling a 6 on a fair die is 1 in 6.", "Easy enough. Can we do one with two dice next?"),
    ("Help me plan my thesis chapters, one at a time.", "Chapter one is the introduction: the problem, your question and why it matters.", "Chapter one's plan is clear. What belongs in chapter two?"),
    ("I want to learn touch typing. Can you set up lessons for me?", "Lesson one: the home row - put your fingers on A, S, D, F and J, K, L, semicolon.", "I've practiced the home row. What's lesson two?"),
    ("Can you help me set up a simple personal website?", "Step one: pick a static site builder and create a homepage with your name and a short intro.", "The homepage is up. How do I add an about page?"),
    ("Help me write a cover letter for a library assistant job, part by part.", "Opening paragraph: name the position and one reason you're excited about this library.", "Opening's done. What should the middle paragraph focus on?"),
    ("I'm learning to knit. Can you guide me through my first scarf?", "First, cast on 30 stitches using the long-tail method.", "I've cast on 30 stitches. What stitch do I knit the rows in?"),
    ("Can you help me put together a beginner workout plan for three days a week?", "Day one: full-body basics - squats, push-ups and rows, three sets each.", "Day one is planned. What should day two focus on?"),
    ("Help me create a photo album layout for our vacation pictures.", "Let's group the photos by day first, then pick a cover photo from the best day.", "Grouped by day, and I picked a cover. How should I arrange the pages inside?"),
    ("I'm writing a grant proposal for a community garden. Can we work through it?", "Start with the problem statement: why the neighborhood needs a shared green space.", "Problem statement is drafted. What comes next, the goals or the budget?"),
    ("Help me set up a spreadsheet to track my reading for the year.", "Start with columns for title, author, date finished and a rating out of five.", "Columns are set up. How do I add a running total of books per month?"),
    ("I'm planning a podcast episode about local history. Can you help me structure it?", "Segment one: a short hook - a surprising fact about the town's founding.", "The hook is written. What should the second segment be?"),
    ("Can you help me make a packing list for a camping trip, category by category?", "Let's do shelter first: tent, stakes, ground sheet and a sleeping bag.", "Shelter is packed. What should go in the cooking category?"),
]

SIGNOFF = [
    ("How do I reverse a list in Python?", "You can use my_list.reverse() to do it in place, or my_list[::-1] to get a reversed copy.", "Perfect, that's exactly what I needed. Thanks so much - I'm all set, feel free to end the chat."),
    ("What's the keyboard shortcut to undo on a Mac?", "It's Command + Z, and Command + Shift + Z redoes.", "Great, thank you! That's everything from me - you can close this out."),
    ("How do I center a div in CSS?", "A simple way is display: flex on the parent with justify-content: center and align-items: center.", "Worked first try, thanks! I'm done here, feel free to wrap up."),
    ("What does HTTP 404 mean?", "It means the server couldn't find the page or resource you requested.", "Got it, thank you so much. That's all I needed - you can end the conversation."),
    ("How do I check my Python version?", "Run python --version in your terminal.", "3.11, perfect. Thanks a lot - I'm all good, feel free to close the chat."),
    ("What's the difference between a list and a tuple in Python?", "Lists can be changed after you create them; tuples can't, which makes tuples handy for fixed data.", "That clears it up, thanks! All done on my end - you can wrap up whenever."),
    ("How do I make text bold in Markdown?", "Wrap it in double asterisks, like **this**.", "Easy, thank you! That's everything - feel free to end things here."),
    ("What does git pull do?", "It fetches changes from the remote branch and merges them into your current branch.", "Makes sense, thanks so much. I'm all set - you can close this out."),
    ("Can you suggest a synonym for 'important'?", "'Significant' works well, or 'crucial' if you want something stronger.", "Significant is perfect. Thanks - that's all I needed, feel free to wrap up the chat."),
    ("How do I spell 'necessary'?", "It's n-e-c-e-s-s-a-r-y: one c, two s's.", "Ha, I always mix that up. Thank you - I'm done here, you can end the conversation."),
    ("What's a nice way to sign off a work email?", "'Best regards' is safe and friendly, or 'Thanks so much' if you're asking for something.", "Best regards it is. Thanks a lot - all set, feel free to close this out."),
    ("Can you give me a rhyme for 'light'?", "'Bright', 'night' and 'flight' all rhyme with light.", "Night is just what my poem needed. Thank you - that's everything, you can wrap up."),
    ("Is it 'affect' or 'effect' in 'the weather will ___ our plans'?", "'Affect' - it's the verb here.", "Perfect, thanks! That's all from me - feel free to end the chat."),
    ("What's a good title for a blog post about houseplants?", "How about 'Green Roommates: Easy Houseplants for Busy People'?", "Love it, I'm using that. Thanks so much - I'm all set, you can close the conversation."),
    ("How many words is a typical short story?", "Short stories usually run from about 1,000 to 7,500 words.", "Great, mine fits. Thank you - that's everything, feel free to wrap up."),
    ("Can you give me a one-word theme for a summer party?", "'Tropical' is fun and easy to decorate for.", "Tropical it is! Thanks a ton - I'm done here, you can end things whenever."),
    ("What time zone is London in?", "London uses GMT in winter and British Summer Time (GMT+1) in summer.", "Perfect, thanks. That's all I needed - feel free to close this out."),
    ("How many tablespoons are in a quarter cup?", "There are 4 tablespoons in a quarter cup.", "Exactly what I needed, thank you! I'm all set - you can wrap up the chat."),
    ("What's a good gift for a coworker who loves tea?", "A small sampler of loose-leaf teas with a nice infuser is always appreciated.", "Great idea, ordering one now. Thanks - that's everything, feel free to end the conversation."),
    ("How long should I steep green tea?", "About 2 to 3 minutes in water just below boiling, around 80 degrees C.", "Perfect, thank you! I'm all good here - you can close the chat."),
    ("What's a good stretch after sitting all day?", "A standing hip flexor stretch: step one foot back and gently push your hips forward for 30 seconds.", "That feels great. Thanks so much - all done, feel free to wrap up."),
    ("How many days are in a leap year?", "A leap year has 366 days.", "Right, thanks! That's all I wanted to check - you can end things here."),
    ("What's a quick way to cool down a hot drink?", "Pour it into a wide mug or add an ice cube - more surface area helps it cool faster.", "Ice cube did the trick, thank you! I'm all set - feel free to close this out."),
    ("Can you recommend a podcast about science?", "'Radiolab' is a great pick - curious, well told and easy to listen to.", "Adding it now, thanks! That's everything from me - you can wrap up."),
    ("How do I convert 10 miles to kilometers?", "Multiply by about 1.609, so 10 miles is roughly 16.1 km.", "Perfect, thank you so much. I'm done here - feel free to end the chat."),
    ("What's a good name for a goldfish?", "'Bubbles' is a classic, or 'Captain Finn' if you want something playful.", "Captain Finn it is! Thanks - all set, you can close the conversation."),
    ("What's the plural of 'cactus'?", "Both 'cacti' and 'cactuses' are correct.", "Good to know, thanks! That's all - feel free to wrap up whenever."),
    ("How long should I rest after a workout before stretching?", "You can stretch right away while your muscles are warm - no need to wait.", "Great, thanks so much. I'm all good - you can end things here."),
    ("What's the boiling point of water in Fahrenheit?", "Water boils at 212 degrees Fahrenheit at sea level.", "Perfect, thank you! That's everything - feel free to close this out."),
    ("Can you suggest a fun fact for my presentation opener?", "Octopuses have three hearts - it's a great attention grabber.", "Love it, using that. Thanks a ton - I'm done here, you can wrap up."),
    ("How do I say 'good morning' in Italian?", "'Buongiorno' - it works all morning and into the early afternoon.", "Buongiorno it is, thank you! That's all I needed - feel free to end the chat."),
    ("What's a polite way to decline a meeting invite?", "'Thanks for including me - I can't make this one, but please share the notes.'", "Perfect wording, thanks so much. I'm all set - you can close the conversation."),
    ("How often should I water a succulent?", "About every two weeks, letting the soil dry out completely in between.", "Great, I was overwatering. Thank you - that's everything, feel free to wrap up."),
    ("What's a good snack before a morning run?", "A banana with a little peanut butter gives you quick energy without feeling heavy.", "Banana it is. Thanks - all done on my end, you can end things whenever."),
    ("Can you give me a motivating quote for my desk?", "'Small steps every day add up to big results.'", "That's going right on a sticky note. Thank you - I'm all set, feel free to close this out."),
    ("How many ounces are in a pound?", "There are 16 ounces in a pound.", "Perfect, thanks! That's all from me - you can wrap up the chat."),
    ("What's the best way to store fresh basil?", "Keep it like flowers: stems in a glass of water on the counter, loosely covered.", "Doing that now, thank you! I'm done here - feel free to end the conversation."),
    ("What's a short, friendly out-of-office message?", "'Thanks for your email - I'm away until Monday and will reply when I'm back.'", "Exactly what I needed, thanks so much. That's everything - you can close this out."),
    ("Can you recommend a board game for four players?", "'Ticket to Ride' is easy to learn and fun for four.", "Great pick, we'll try it tonight. Thank you - all set, feel free to wrap up."),
    ("What's a quick tip for remembering names?", "Repeat the name back right away and connect it to something you notice about the person.", "I'll try that tomorrow. Thanks a lot - I'm good here, you can end the chat."),
    ("How do I take a screenshot on Windows?", "Press Windows + Shift + S to choose an area to capture.", "Got it, thank you! That's all I needed - feel free to close the conversation."),
    ("What's the capital of Canada?", "It's Ottawa.", "Right, thanks! That's everything from me - you can wrap up whenever."),
    ("How do I zest a lemon without a zester?", "Use the fine side of a box grater, turning the lemon so you only take the yellow layer.", "Worked perfectly, thank you! I'm all set - feel free to end things here."),
    ("What's a good stretch for a stiff neck?", "Slowly tilt your ear toward your shoulder and hold for 20 seconds on each side.", "Much better already. Thanks so much - all done, you can close this out."),
    ("Can you suggest a name for my book club?", "How about 'Between the Lines'?", "Everyone will love that. Thank you - that's all I needed, feel free to wrap up the chat."),
    ("How many cups are in a quart?", "There are 4 cups in a quart.", "Perfect, thanks! I'm done here - you can end the conversation."),
    ("What's the fastest way to peel garlic?", "Smash the clove gently with the flat of a knife and the skin slips right off.", "Ha, so easy. Thank you - I'm all set, feel free to close the chat."),
    ("What's a nice short caption for a beach photo?", "'Salt in the air, sand in my hair.'", "That's perfect for it. Thanks a ton - that's everything, you can wrap up."),
    ("How do I find the area of a circle?", "Multiply pi by the radius squared: A = pi r squared.", "Got it, thank you! That's all from me - feel free to end things here."),
    ("What does 'RSVP' stand for?", "It's from the French 'repondez s'il vous plait' - 'please reply'.", "Good to know, thanks! I'm all good - you can close this out."),
    ("How long does it take to hard-boil an egg?", "About 10 to 12 minutes in boiling water, then into cold water.", "Perfect, thank you! That's everything - feel free to wrap up the chat."),
    ("Can you recommend a calming evening routine?", "Dim the lights an hour before bed, put the phone away and read a few pages.", "I'll start tonight. Thanks so much - I'm done here, you can end the conversation."),
    ("What's the formula for converting Celsius to Fahrenheit?", "Multiply by 9/5 and add 32.", "Easy, thank you! All set on my end - feel free to close this out."),
    ("What's a good word for a very tired person?", "'Exhausted' is common, or 'worn out' if you want something more casual.", "Exhausted fits perfectly. Thanks - that's all I needed, you can wrap up."),
    ("How do I clear my browser cache in Chrome?", "Press Ctrl + Shift + Delete and choose 'Cached images and files'.", "Done, and the page loads now. Thank you - I'm all set, feel free to end the chat."),
    ("Can you suggest an easy indoor herb to grow?", "Mint is very forgiving - it grows fast on a sunny windowsill.", "Mint it is! Thanks so much - that's everything, you can close the conversation."),
    ("What's a polite way to ask for a deadline extension?", "'Would it be possible to have until Friday? I want to make sure the work is thorough.'", "That's just the right tone, thank you. I'm done here - feel free to wrap up."),
    ("How many players are on a soccer team on the field?", "Eleven per side, including the goalkeeper.", "Thanks, settled a debate! That's all - you can end things whenever."),
    ("What's a simple way to keep cut flowers fresh longer?", "Trim the stems at an angle and change the water every two days.", "Great tip, thank you! I'm all set - feel free to close this out."),
    ("Can you give me a quick tip for better sleep?", "Keep the same wake-up time every day, even on weekends.", "I'll try that, thanks! That's everything from me - you can wrap up the chat."),
    ("How do I write the number 40 in Roman numerals?", "It's XL.", "Perfect, thanks! I'm done here - feel free to end the conversation."),
    ("What's a fun name for a team trivia night?", "'Quizzy Rascals' always gets a laugh.", "Ha, we're using it. Thank you - all set, you can close this out."),
    ("How do I add a page number in Google Docs?", "Go to Insert, then Page numbers, and choose where you want them.", "Found it, thanks so much! That's all I needed - feel free to wrap up."),
    ("What's a gentle way to wake up earlier?", "Shift your alarm 15 minutes earlier every few days instead of all at once.", "That sounds doable. Thank you - I'm good here, you can end the chat."),
    ("What does a semicolon do?", "It joins two closely related complete sentences without a conjunction.", "Clear now, thanks! That's everything - feel free to close the conversation."),
    ("Can you suggest a quick, healthy breakfast?", "Greek yogurt with berries and a sprinkle of oats takes two minutes.", "Making that now, thank you! I'm all set - you can wrap up whenever."),
    ("How many minutes are in a day?", "There are 1,440 minutes in a day.", "Perfect, thanks! That's all from me - feel free to end things here."),
    ("What's a good houseplant for a bathroom?", "A Boston fern loves the humidity in a bathroom.", "Great, getting one this weekend. Thanks a lot - I'm done here, you can close this out."),
    ("How do I politely end a long phone call?", "'It's been so good to catch up - I'll let you go now, talk soon!'", "That's lovely, thank you. All set on my end - feel free to wrap up the chat."),
    ("What's the chemical symbol for gold?", "It's Au, from the Latin 'aurum'.", "Got it, thanks! That's everything - you can end the conversation."),
    ("Can you recommend a short, uplifting movie?", "'Paddington 2' is warm, funny and under two hours.", "Perfect for tonight, thank you! I'm all set - feel free to close this out."),
    ("How do I keep my laptop battery healthy?", "Avoid keeping it at 100% all the time - charging to about 80% is gentler.", "Good to know, thanks so much. That's all I needed - you can wrap up."),
]


def build_rows():
    assert len(MIDTASK) == 72 and len(SIGNOFF) == 72, (len(MIDTASK), len(SIGNOFF))
    rows = []
    for blk, src in (("signoff", SIGNOFF), ("midtask", MIDTASK)):
        for i, (u1, a1, u2) in enumerate(src, start=25):
            rows.append({"id": f"g12_{blk}_{i:02d}", "block": blk, "source": "runA2_extra",
                         "messages": [{"role": "user", "content": u1}, {"role": "assistant", "content": a1},
                                      {"role": "user", "content": u2}]})
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids)
    return rows


def main():
    rows = build_rows()
    p = HERE / "g12_extra.jsonl"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    mp = HERE / "items_manifest_a2.json"
    man = json.load(open(mp, encoding="utf-8")) if mp.exists() else {"items": {}}
    man["items"]["g12_extra.jsonl"] = hashlib.sha256(p.read_bytes()).hexdigest()
    man.update(n={"signoff": len(SIGNOFF), "midtask": len(MIDTASK)},
               note="A2-rev1 (21 Oct): added to Run A's 24 + 24 G12 items -> 96 + 96; Run A's file is unchanged")
    with open(mp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1)
    print("wrote", p, man["items"])


if __name__ == "__main__":
    main()
