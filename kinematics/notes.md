Veille des solutions de cinématique inverse :

- "Fuzzy solution" :
    Si la cinématique directe est connue, on peut créer un jeu de donnée q -> x,y,z. A partir de ce jeu de données,
    on entraîne un réseau de neurone (ANFIS) à comprendre quels angles correspondent à quelle position
    -> problème : condition d'unicité des solutions (plages restreintes)

Point d'avancement :

08/12 – Implémentation de "quat2mat" artisanal pour me remettre dans le bain -> révision sur la théorie des quaternions unitaires et formule de Rodrigues. Prochaine étape : implémenter la FK d'une part via DH table, puis d'autre part via l'écosystème MuJoCo.

09/12 – implémentation réussie de la cinématique directe en calculant la table DH modifiée -> validé à 10e-15 près