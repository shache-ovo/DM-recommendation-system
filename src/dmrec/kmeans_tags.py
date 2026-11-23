"""Colab 실험에서 수작업으로 선택한 태그. 별칭 통합은 적용하지 않는다."""

# A: 음식 형태, 메뉴 종류
TYPE_TAGS = set("""
appetizers beverages breads candy casseroles condiments-etc
desserts dips finger-food frozen-desserts main-dish
one-dish-meal salads sandwiches side-dishes snacks soups-stews
bar-cookies biscotti bread-pudding brownies cake-fillings-and-frostings
cakes cheesecake chocolate-chip-cookies cobblers-and-crisps
coffee-cakes cookies-and-brownies cupcakes drop-cookies fudge
hand-formed-cookies ice-cream pies pies-and-tarts puddings-and-mousses
rolled-cookies sugar-cookies tarts
crusts-pastry-dough-2 granola-and-porridge muffins pancakes-and-waffles
pumpkin-bread quick-breads rolls-biscuits scones sourdough
burgers chili curries gumbo lasagna lasagne macaroni-and-cheese
mashed-potatoes meatballs meatloaf omelets-and-frittatas
pasta pasta-rice-and-grains elbow-macaroni pasta-elbow-macaroni
pasta-rice-and-grains-elbow-macaroni manicotti pasta-shells penne
pizza pot-pie ravioli-tortellini rice roast-beef savory-pies
spaghetti stews stir-fry stuffings-dressings turkey-burgers veggie-burgers wings
bisques-cream-soups chowders clear-soups stocks
chutneys jams-and-preserves jellies marinades-and-rubs
salad-dressings salsas sauces savory-sauces spreads sweet-sauces
cocktails punch shakes smoothies
""".split())

# B에서 추가할 정보: 요리 문화, 지역
TYPE_ADD_REGION_TAGS = set("""
african american amish-mennonite argentine asian australian austrian
baja beijing belgian brazilian british-columbian
cajun californian cambodian canadian cantonese caribbean
central-american chilean chinese colombian costa-rican creole cuban
czech danish dutch ecuadorean egyptian english ethiopian european
filipino finnish french georgian german greek guatemalan
hawaiian honduran hunan hungarian icelandic indian indonesian
iranian-persian iraqi irish italian japanese
jewish-ashkenazi jewish-sephardi korean laotian lebanese libyan
malaysian mexican micro-melanesia middle-eastern midwestern
mongolian moroccan native-american nepalese new-zealand nigerian
north-american northeastern-united-states norwegian oaxacan ontario
pacific-northwest pakistani palestinian pennsylvania-dutch peruvian
polish polynesian portuguese puerto-rican quebec russian
saudi-arabian scandinavian scottish somalian soul
south-african south-american south-west-pacific
southern-united-states southwestern-united-states
spanish sudanese swedish swiss szechuan tex-mex thai turkish
venezuelan vietnamese welsh
""".split())