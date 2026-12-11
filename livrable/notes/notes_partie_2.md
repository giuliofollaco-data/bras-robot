La partie 2 regroupe l'ensemble de la progression concernant la cinématique directe (forward kinematics)
Je propose de subdiviser cette partie en :
- Récapitulatif de la démarche de cette partie : covention dh -> dh table -> transformations homogène de SE(3) -> forward(q) donne la position du gripper de manière analytique
- Conventions de Denavit-Hartenberg modifiée : expliquer ce que c'est, à quoi ça sert puis fournir le placement des repères sur le schéma cinématique. Pour cela : récupérer le squelette de la figure 2, ajouter les repères selon le fichier @schéma_cinématique_dh_modifié.
- Algorithme d'extraction de la table DH : principe de l'algorithme (application bête et méchante de la convention dh modifiée + extraction des données issues de robot.data), résultat (tableau de la table avec ses valeurs)
- Fonction forward(q) : q = configuration angulaire -> sortie = repère du gripper (T^world_ee(q)). Expliquer le principe succint des transformations homogènes successives.
- Validation croisée avec MuJoCo : expliquer succintement la démarche et commenter les graphiques
- Ajouter la partie sur le workspace : à faire

Conseil transverse : on ne fait pas un cours, on retrace simplement mon apprentissage donc pas la peine de descendre trop dans la théorie. Simplemen retracer ce que j'ai appris lors de ces modules.