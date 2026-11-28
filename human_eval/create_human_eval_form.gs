/**
 * Creates the G8 human-evaluation Google Form (30 aspect pairs).
 * How to use: go to https://script.google.com -> New project -> paste this whole file ->
 * click Run (function createForm) -> allow access -> open the links printed in the Execution log.
 */
const PAIRS = [
 {
  "id": 1,
  "a": "I stopped in for dinner and a drink & was thoroughly pleased",
  "aa": "dinner",
  "b": "The dessert of fried bananas and ice cream ended a great experience",
  "ba": "fried bananas"
 },
 {
  "id": 2,
  "a": "Complimentary with the meal were two pieces of bruschetta ( very nice ) and a small loaf of crusty Italian bread , which is served with butter packets ( which perhaps only I find strange for an Italian restaurant",
  "aa": "Italian bread",
  "b": "FOOD REVIEWIf you're looking for quality meal that is quick and affordable , the Fountain has you covered",
  "ba": "meal"
 },
 {
  "id": 3,
  "a": "Love going here for happy hour or dinner",
  "aa": "dinner",
  "b": "It's a mix of strange ingredients- brisket , egg , pimento cheese but combined they are an amazing flavor combination",
  "ba": "flavor combination"
 },
 {
  "id": 4,
  "a": "The fruit was fresh and the coffee was great",
  "aa": "coffee",
  "b": "They grill their steaks over oak and citrus Wood and the smoky flavor is to die for",
  "ba": "flavor"
 },
 {
  "id": 5,
  "a": "Went here for dinner on opening day and was SO HAPPY I DID",
  "aa": "dinner",
  "b": "Their fried green tomato appetizer was a great way to kick off the meal",
  "ba": "fried green tomato appetizer"
 },
 {
  "id": 6,
  "a": "Everything here is made from scratch and you can taste the freshness of the ingredients",
  "aa": "ingredients",
  "b": "Don't miss this one and be sure to try one of the lamb dishes , the shank entree excellent",
  "ba": "shank entree"
 },
 {
  "id": 7,
  "a": "The crust is always cooked to the perfect crunchy texture and there's a great beer selection here",
  "aa": "crust",
  "b": "It has just won out as my favorite Italian restaurant",
  "ba": "Italian restaurant"
 },
 {
  "id": 8,
  "a": "but I had a bout $8 bucks invested in this roll of disappointment , I was already at my office and did not have an alternative breakfast",
  "aa": "$8 bucks",
  "b": "i asked our waiter to please double check with the chef because this is not lobster , i expressed that i have not eaten beef or pork since 1994 , and that it would make me ill",
  "ba": "beef or pork"
 },
 {
  "id": 9,
  "a": "The beer was cold and the wings were very tasty",
  "aa": "wings",
  "b": "***update--- just ate there again and they got our complex delivery perfect and the food was excellent",
  "ba": "food"
 },
 {
  "id": 10,
  "a": "I recommend the Luke burger ( even though I believe it is sacrilegious to order a burger at an establishment such as this , however this is THE exception",
  "aa": "Luke burger",
  "b": "All that good food , I still have to give props to our server",
  "ba": "food"
 },
 {
  "id": 11,
  "a": "Great outdoor place with a wine selection you can't find anywhere else ( not your typical wines you find in the grocery )",
  "aa": "wine selection",
  "b": "At first , when it was just the owner at the one store on linbergh , the food was amazing",
  "ba": "owner"
 },
 {
  "id": 12,
  "a": "It certainly didn't seem a priority to get us our menus , but once they did , the service was pretty on point",
  "aa": "menus",
  "b": "Overall , very uninspired food",
  "ba": "food"
 },
 {
  "id": 13,
  "a": "I've ate just about everything they have on the menu and I'd say their burgers are great",
  "aa": "menu",
  "b": "Beans were very good , full of flavor",
  "ba": "Beans"
 },
 {
  "id": 14,
  "a": "Vaughn and Mark are so kind , we will absolutely be back to get that same service",
  "aa": "service",
  "b": "Not only was the price great for an all-you-can-enjoy feast , but the food is delicious and homemade",
  "ba": "food"
 },
 {
  "id": 15,
  "a": "However , as we walked through the restaurant to the back room , way too many tables were empty that it made no sense that they acted that way",
  "aa": "restaurant",
  "b": "All the food was under or over cooked",
  "ba": "food"
 },
 {
  "id": 16,
  "a": "I brought my 11 month old there to meet a friend for lunch and we had a great time and a great meal",
  "aa": "lunch",
  "b": "Also , it was a whole trout , which , to be fair , is stated on the menu , but I do wish that the server or waitress would have explained a better way to debone the fish or offer to do it for us",
  "ba": "whole trout"
 },
 {
  "id": 17,
  "a": "We had lunch at the 2nd vineyard of the day , which was very good - choice of sandwich and a pasta salad side with chips and a cookie ( the cookies are awesome )",
  "aa": "cookies",
  "b": "This cozy Center City spot not only serves an amazing ( and dare I say , a contender for the best ) brunch in Philly , the staff really make you feel at home",
  "ba": "staff"
 },
 {
  "id": 18,
  "a": "Leaving the restaurant , I was glad that I had tried No Menu Monday , but did wonder what the meal would have been like had I ordered off the menu",
  "aa": "No Menu Monday",
  "b": "The drinks were top notch and the food was something out of this world",
  "ba": "food"
 },
 {
  "id": 19,
  "a": "Fried chicken slider , BLT slider , monte cristo and Cuban were all fantastic",
  "aa": "Fried chicken slider",
  "b": "Go here and enjoy the atmosphere , the personal service and delicious Caribbean fare",
  "ba": "atmosphere"
 },
 {
  "id": 20,
  "a": "The dessert of fried bananas and ice cream ended a great experience",
  "aa": "fried bananas",
  "b": "Great place to order a fresh bagel and have a relaxing seat and enjoy breakfast",
  "ba": "seat"
 },
 {
  "id": 21,
  "a": "Also , it was a whole trout , which , to be fair , is stated on the menu , but I do wish that the server or waitress would have explained a better way to debone the fish or offer to do it for us",
  "aa": "whole trout",
  "b": "It was a great place for a quiet , intimate dinner",
  "ba": "place"
 },
 {
  "id": 22,
  "a": "Sausage was cold and the sandwich was about 1/2 the size of the picture on the menu",
  "aa": "Sausage",
  "b": "Crème brûlée was excellent as was Tim's attentive service",
  "ba": "service"
 },
 {
  "id": 23,
  "a": "This is the McDonalds closest to my home , but I will forever drive any distance to find another bc it's a terrible restaurant",
  "aa": "restaurant",
  "b": "We sat outside on the veranda , enjoying our yummy food and the lovely December weather",
  "ba": "December weather"
 },
 {
  "id": 24,
  "a": "Not only is the food awesome , but the owner ( Joe Vuskovich ) is a local celebrity",
  "aa": "food",
  "b": "This pizzeria is new to the area so I was actually pretty stoked to check them out and unfortunately my first experience is not what I expected",
  "ba": "pizzeria"
 },
 {
  "id": 25,
  "a": "Also , it was a whole trout , which , to be fair , is stated on the menu , but I do wish that the server or waitress would have explained a better way to debone the fish or offer to do it for us",
  "aa": "server or waitress",
  "b": "A breakfast petito & Animo MD juice destroy any hangover",
  "ba": "breakfast petito"
 },
 {
  "id": 26,
  "a": "The pesto sauce was perfect , not overpowering the delicate pasta",
  "aa": "pesto sauce",
  "b": "My most recent visit was only for some pastries and a quick lunch , so I didn't have time to browse the huge selection of Italian delights",
  "ba": "visit"
 },
 {
  "id": 27,
  "a": "The food/snacks were great and the portions generous but of course the alcohol is the star",
  "aa": "food/snacks",
  "b": "On the downside , all of the drinks seemed to have some combination of ginger , lime , and honey with the main difference being the kind of liquor you wanted in your drink",
  "ba": "drinks"
 },
 {
  "id": 28,
  "a": "but why would I want to expose my taste buds to a substandard meal to enjoy some rice wine",
  "aa": "meal",
  "b": "They were VERY short of staff yesterday but the waiter was extremely sorry & did the best he could",
  "ba": "waiter"
 },
 {
  "id": 29,
  "a": "I had the tortelloni pansotti , and i think it was the best pasta I've ever had",
  "aa": "pasta",
  "b": "Like our table had a contagious disease that prevented us from getting food in a timely manner , and getting drink and condiment refills too , regardless of the *empty* cups on the edge of the table",
  "ba": "cups"
 },
 {
  "id": 30,
  "a": "Amazes me that management allows such a huge lack in customer service",
  "aa": "customer service",
  "b": "I am pretty sure they used frozen peas in the tortellini dish , which is fine with me as long as you make sure the peas are thawed before you serve it",
  "ba": "tortellini dish"
 }
];

function createForm() {
  const form = FormApp.create('Which aspect is talked about more positively? (G8 ABSA study)');
  form.setDescription(
    'Each question shows two review sentences, A and B, each with one highlighted aspect (a thing being reviewed).\n' +
    'Read both and choose which aspect the writer talks about MORE POSITIVELY.\n' +
    'Choose "Same" if both are about equally positive (or equally negative).\n' +
    'Judge only the named aspect, not the whole sentence. There are no right answers; go with your first impression. About 10 minutes.\n\n' +
    'Your answers are used only for a student course project (DSF, Thapar Institute).');
  form.setCollectEmail(false);
  form.setProgressBar(true);
  form.setShuffleQuestions(false);
  form.addTextItem().setTitle('Your name or initials').setRequired(true);
  PAIRS.forEach(function (p) {
    form.addMultipleChoiceItem()
      .setTitle('Pair ' + p.id)
      .setHelpText('A: "' + p.a + '"\n   -> aspect: ' + p.aa.toUpperCase() +
                   '\n\nB: "' + p.b + '"\n   -> aspect: ' + p.ba.toUpperCase())
      .setChoiceValues(['A', 'B', 'Same'])
      .setRequired(true);
  });
  const sheet = SpreadsheetApp.create('G8 human evaluation responses');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());
  Logger.log('Share this link with raters: ' + form.getPublishedUrl());
  Logger.log('Edit the form: ' + form.getEditUrl());
  Logger.log('Responses sheet: ' + sheet.getUrl());
}
