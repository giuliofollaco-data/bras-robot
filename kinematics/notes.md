Veille des solutions de cinématique inverse :

- "Fuzzy solution" :
    Si la cinématique directe est connue, on peut créer un jeu de donnée q -> x,y,z. A partir de ce jeu de données,
    on entraîne un réseau de neurone (ANFIS) à comprendre quels angles correspondent à quelle position
    -> problème : condition d'unicité des solutions (plages restreintes)