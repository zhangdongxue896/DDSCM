
import numpy as np
import math

from numpy.random import random

def GenereMatriceDistance(data, n, p, liste, dist, f_dist):
    for i in range(n):
        dist[i][i] = 0

    if liste is not None:
        for i in range(n):
            for j in range(i+1, n):
                dist[i][j] = f_dist(data[liste[i]], data[liste[j]], p)
                dist[j][i] = dist[i][j]
    else:
        for i in range(n):
            for j in range(i+1, n):
                dist[i][j] = f_dist(data[i], data[j], p)
                dist[j][i] = dist[i][j]

def CalculCostEnd(data, n, p, prototype, n_proto, f_dist):
    Max_dist = np.zeros(n_proto)
    weight = np.zeros(n_proto)
    cost = 0

    for i in range(n_proto):
        for j in range(n):
            d_calc = f_dist(data[j], prototype[i], p)
            if d_calc < Max_dist[i]:
                Max_dist[i] = d_calc
                winner = j
        weight[winner] += 1
        cost += weight[i] * Max_dist[i]

    cost /= n

    return cost

def EcritFile(fichier, Open, vecteur, n):
    try:
        if Open == 1:
            mode = 'w'
        else:
            mode = 'a'
        with open(fichier, mode) as f:
            for i in range(n):
                f.write(f"{vecteur[i]:.4f}\n")
            f.write("\n")
        return 1
    except:
        return 0


def DisablePrototype(d_max, dist_proto, N_proto, disable):
    for i in range(N_proto - 1):
        if d_max[i] < 0.5 * dist_proto[i]:
            disable[i] = 1
        else:
            disable[i] = 0

def InegalTriangular(D_cluster, D_nearest, Cluster_actuel, Cluster_candidat):
    if D_cluster[Cluster_actuel][Cluster_candidat] >= 2 * D_nearest:
        return 0
    else:
        return 1

def fmax(a, b):
    if a > b:
        return a
    else:
        return b

def fmin(a, b):
    if a < b:
        return a
    else:
        return b

def max(a, b):
    if a > b:
        return a
    else:
        return b

def min(a, b):
    if a < b:
        return a
    else:
        return b


def d_Eucl(i1, i2, n):
    d = 0

    for i in range(n):
        d += (i1[i] - i2[i]) ** 2

    if d != 0.0:
        d = math.sqrt(d)
        return d
    else:
        return 0


def FindNewInstance_PROBA(data, I, P, N_instance):
    NewInstance = N_instance - 1
    Data_NewInstance = I.Liste_selectionne[NewInstance]
    I.Nearest_proto[Data_NewInstance] = NewInstance

    if N_instance > 1:
        I.Weight[N_instance - 1] = 1
        I.Weight[I.WorseWinner] = I.Weight[I.WorseWinner] - 1

    I.WorseWinner = -1
    for i in range(P.n):
        if I.free[i] == 1:
            winner = I.Nearest_proto[i]
            if I.disable[I.Nearest_proto[i]] == 0:
                if InegalTriangular(I.D_cluster, I.Nearest[i], I.Nearest_proto[i], NewInstance):
                    dist = P.fdist(data[i], data[Data_NewInstance], P.p)
                    if dist < I.Nearest[i]:
                        I.Nearest[i] = dist
                        I.Weight[winner] = I.Weight[winner] - 1
                        I.Weight[NewInstance] = I.Weight[NewInstance] + 1
                        I.Nearest_proto[i] = NewInstance
                        winner = NewInstance

            if I.Nearest[i] >= I.Pre_distance[winner]:
                I.Pre_distance[winner] = I.Nearest[i]
                I.Pre_individu[winner] = i

    maxW = 0
    maxD = 0
    for i in range(N_instance):
        if I.Weight[i] >= maxW:
            maxW = I.Weight[i]
        if I.Pre_distance[i] >= maxD:
            maxD = I.Pre_distance[i]

    MaxScore = 0
    for i in range(N_instance):
        p1 = I.Weight[i] / maxW
        p2 = I.Pre_distance[i] / maxD
        if p1 * p2 > MaxScore:
            MaxScore = p1 * p2
            I.WorseWinner = i

    if I.WorseWinner == -1:
        return -1
    else:
        return I.Pre_individu[I.WorseWinner]


def CalculCost(I, P, N_instance):
    CostC = 0
    Dist = 0
    for i in range(N_instance):
        CostC = CostC + I.Weight[i] * (I.Pre_distance[i])
        Dist += I.Pre_distance[i]

    CostC /= (P.n * I.Max_distance)
    P.Cost_n[N_instance - 1] = CostC

    if CostC < P.Granularity:
        return 1
    else:
        return 0


def Update1knnPrototype(data, I, P, N_instance):
    MAX_CLUSTER=100
    if N_instance == 1:
        I.Ave_d1nn_proto = I.Pre_distance[I.WorseWinner]
    else:
        I.Ave_d1nn_proto = (I.Ave_d1nn_proto * (N_instance) - I.d1nn_proto[I.WorseWinner] + 2 * I.Pre_distance[
            I.WorseWinner]) / (N_instance + 1)

    for i in range(N_instance):
        I.D_cluster[i][N_instance] = P.fdist(data[I.Liste_selectionne[i]], data[I.Pre_individu[I.WorseWinner]], P.p)
        I.D_cluster[N_instance][i] = I.D_cluster[i][N_instance]

    if P.Auto == 1 or P.Save == 1:
        I.Nearest_between[I.WorseWinner] = N_instance - 1
        I.Nearest_between[N_instance - 1] = I.WorseWinner

        if N_instance < MAX_CLUSTER:
            I.Nearest_first[N_instance] = N_instance
        else:
            min_d = 1000
            for j in range(MAX_CLUSTER):
                if I.D_cluster[N_instance][j] < min_d:
                    min_d = I.D_cluster[N_instance][j]
                    I.Nearest_first[N_instance] = j

        if N_instance <= MAX_CLUSTER:
            for i in range(P.n):
                I.data_proto[i][N_instance - 1] = I.Nearest[i]

        I.d1nn_proto[I.WorseWinner] = I.Pre_distance[I.WorseWinner]
        I.d1nn_proto[N_instance] = I.Pre_distance[I.WorseWinner]

    I.Inertie_1knn[N_instance - 1] = I.Ave_d1nn_proto


def UpdateAlgorithm(I, N_instance, Data_Newinstance):
    if Data_Newinstance != -1:
        I.Nearest[Data_Newinstance] = 0
        I.free[Data_Newinstance] = 0
        I.Liste_selectionne[N_instance] = Data_Newinstance


def ProcessCriteria(N_instance, I, P):
    dmin = 100000
    dmax = 0
    M = 0

    if P.Auto == 0:
        return

    for i in range(N_instance):
        if I.Pre_distance[i] < dmin:
            if I.Weight[i] > P.NbPointsNoise:
                dmin = I.Pre_distance[i]

        if I.Pre_distance[i] > dmax:
            dmax = I.Pre_distance[i]

        M += I.Pre_distance[i]

    P.dav_1knn[N_instance - 1] = M / (N_instance)
    P.d_1knn[N_instance - 1] = dmax
    P.d_1knnmin[N_instance - 1] = dmin


def InitBoucle(I, N_instanceOld, New_instance):
    I.Liste_selectionne[N_instanceOld] = New_instance

    if N_instanceOld > 0:
        DisablePrototype(I.Pre_distance, I.D_cluster[N_instanceOld], N_instanceOld + 1, I.disable)

    for i in range(N_instanceOld + 1):
        I.Pre_distance[i] = 0
        I.Pre_individu[i] = -1
        I.Dist_limite[i] = 0


def UpdateWithGravity(data, I, P, N_instance):
    for i in range(N_instance):
        for j in range(P.p):
            P.pattern[i][j] = 0

    for i in range(P.n):
        winner = I.Nearest_proto[i]
        for j in range(P.p):
            P.pattern[winner][j] = P.pattern[winner][j] + data[i][j]

    for i in range(N_instance):
        for j in range(P.p):
            P.pattern[i][j] /= I.Weight[i]

    return 1

class ParamFCNNrule:
    def __init__(self):
        self.SansStep2 = 0
        self.TradeoffDensite = 2
        self.FactorDistance = 1
        self.Thres_RatioKmin = 0.9
        self.Thres_RatioKmax = 0.9
        self.Thres_d_1knn = 15.0
        self.Thres_Wt_1knn = 10.0
        self.Thres_SequenceD = 15
        self.Thres_SequenceW = 5
        self.Thres_EcartN = 90
        self.Thres_EcartW = 5.0
        self.Thres_FreqW = 0.9
        self.Ratio_distance = 0.5
        self.Coef = 0.8
        self.V_seuilH = 50
        self.C_seuilH = 2
        self.V_seuilB = 20
        self.C_seuilB = 1
        self.Option_Alea_Cleaning_1 = 0
        self.Option_Alea_Cleaning_2 = 0
        self.Option_Alea_Bruit = 0
        self.Option_Alea_step2 = 1
        self.Init_Aleatoire = 1
        self.Seuil_massique = 0.2
        self.Option_Assymptotique = 0
        self.DensiteMin = 10
        self.NbPointsMin = 1
        self.Granularity = 0.01
        self.NbPointsNoise = 0
        self.OccMin = 10
        self.Auto = 0
        self.L_pattern = 1
        self.Save = 0
        self.p = 1
        self.Epsilon_Assymptote = 0.001
        self.Epsilon_R = 0.01
        self.Plage_R = 5
        self.Dist_Noise = 1.25
        self.Dist_Connexity = 1.1
        self.Barycentre = 0
        self.Save = 0
        self.Option_Alea_Bruit = 1
        self.Mass_WeightCriterion = 1
        self.Mass_OptionFinal = 1
        self.ActifMasse = 0
        self.S2_Option_all = 0
        self.S2_Beta = 1.5
        self.Ratio_achieved = 0
        self.Tha_achieved = 0
        self.Nb_distance = 0

def InitSingleParamFCNNrule(P):
    P.SansStep2 = 0
    P.TradeoffDensite = 2
    P.FactorDistance = 1
    P.Thres_RatioKmin = 0.9
    P.Thres_RatioKmax = 0.9
    P.Thres_d_1knn = 15.0
    P.Thres_Wt_1knn = 10.0
    P.Thres_SequenceD = 15
    P.Thres_SequenceW = 5
    P.Thres_EcartN = 90
    P.Thres_EcartW = 5.0
    P.Thres_FreqW = 0.9
    P.Ratio_distance = 0.5
    P.Coef = 0.8
    P.V_seuilH = 50
    P.C_seuilH = 2
    P.V_seuilB = 20
    P.C_seuilB = 1
    P.Option_Alea_Cleaning_1 = 0
    P.Option_Alea_Cleaning_2 = 0
    P.Option_Alea_Bruit = 0
    P.Option_Alea_step2 = 1
    P.Init_Aleatoire = 1
    P.Seuil_massique = 0.2
    P.Option_Assymptotique = 0
    P.DensiteMin = 10
    P.NbPointsMin = 1
    P.Granularity = 0.01
    P.NbPointsNoise = 0
    P.OccMin = 10
    P.Auto = 0
    P.L_pattern = 1
    P.Save = 0
    P.p = 1
    P.Epsilon_Assymptote = 0.001
    P.Epsilon_R = 0.01
    P.Plage_R = 5
    P.Dist_Noise = 1.25
    P.Dist_Connexity = 1.1
    P.Barycentre = 0
    P.Save = 0
    P.Option_Alea_Bruit = 1
    P.Mass_WeightCriterion = 1
    P.Mass_OptionFinal = 1
    P.ActifMasse = 0
    P.S2_Option_all = 0
    P.S2_Beta = 1.5
    P.Ratio_achieved = 0
    P.Tha_achieved = 0

def InitParamFCNNrule(n):
    P = ParamFCNNrule()
    pmax = 20

    P.n = n
    P.fdist = d_Eucl
    P.Ave_d1nn_proto = [0] * n
    P.d_1knn = [0] * n
    P.d_1knnmin = [0] * n
    P.weight_1knn = [0] * n
    P.dav_1knn = [0] * n
    P.dec_1knn = [0] * n
    P.Wt_1knn = [0] * n
    P.Wtnext_1knn = [0] * n
    P.WI1_1knn = [0] * n
    P.WI2_1knn = [0] * n
    P.II_g = [0] * n
    P.II_1knn = [0] * n
    P.R_massique = [0] * n
    P.Inertie_proto = [0] * n
    P.Cost_n = [0] * n
    P.pattern = [[0] * pmax for _ in range(n)]
    P.MaxClusterMemory = n

    for i in range(n):
        P.Cost_n[i] = float('inf')
        P.d_1knn[i] = 0
        P.d_1knnmin[i] = 0
        P.weight_1knn[i] = 0
        P.dav_1knn[i] = 0
        P.dec_1knn[i] = 0
        P.Wt_1knn[i] = 0
        P.Wtnext_1knn[i] = 0
        P.WI1_1knn[i] = 0
        P.WI2_1knn[i] = 0
        P.II_g[i] = 0
        P.II_1knn[i] = 0
        P.Ave_d1nn_proto[i] = 0
        P.Inertie_proto[i] = 0
        P.R_massique[i] = 0
    P.MaxCluster = n

    for i in range(1000):
        P.Nb_distance[i] = 0
        P.Nb_TriangularTest[i] = 0

    return P



def test_fin(I, P, N_instance):
    if N_instance >= P.MaxCluster or N_instance == P.n - 1:
        return 1

    if P.Auto == 1:
        if P.d_1knn[N_instance - 1] < I.Ref_distance:
            return 1

    return 0


def select_instance_with_liste(pattern, p, liste_det, n_inst, Min, weightG, data):
    Nb = 0

    if weightG is not None:
        for i in range(n_inst):
            if weightG[i] >= Min:
                for j in range(p):
                    data[Nb][j] = pattern[liste_det[i]][j]
                weightG[Nb] = weightG[i]
                Nb += 1
    else:
        for i in range(n_inst):
            for j in range(p):
                data[Nb][j] = pattern[liste_det[i]][j]
            Nb += 1

    return Nb

class Internal:
    def __init__(self):
        self.N_instance_Extreme = 0
        self.D_distance_Extreme = 0.0
        self.disable = []
        self.Nearest_proto = []
        self.Nearest_between = []
        self.Pre_individu = []
        self.Liste_selectionne = []
        self.free = []
        self.rep = []
        self.Max_distance = 0.0
        self.Treshold_groupe = 0.0
        self.Inertie_proto = []
        self.D_cluster = []
        self.data_proto = []
        self.dmaxPrototype = []
        self.Dist_limite = []
        self.Nearest = []
        self.Nearest_first = []
        self.Pre_distance = []
        self.Order_selection = []
        self.Weight = []
        self.WorseWinner = 0
        self.Ratio_massique = 0.0
        self.d1nn_proto = []
        self.Ave_d1nn_proto = 0.0
        self.C_proto = []
        self.CostP = []
        self.CostS = []
        self.C_Oldproto = []
        self.Inertie_1knn = []
        self.Distribution_dMax = []
        self.C_stable = 0
        self.Distribution_Weight = []
        self.Liste_pattern = []
        self.alpha_M = 0.0
        self.beta_M = 0.0
        self.alpha_m = 0.0
        self.beta_m = 0.0
        self.Tr = None
        self.Seuil_instance_Ratio = 0
        self.Seuil_instance_Inertie = 0
        self.Nb_isole = 0
        self.Nb_bruit = 0
        self.Ref_OK = 0
        self.Occmin = 0
        self.N_groupe = 0
        self.Ref_distance = 0.0
        self.Mass_Weight_Criterion = 0
        self.Mass_OptionFinal = 0


def InitParametres(data, I, P):
    n = len(data)
    p = len(data[0])
    winner = 0
    d_min = 100000

    for i in range(P.MaxCluster):
        for j in range(P.MaxCluster):
            I.D_cluster[i][j] = 0

    for i in range(P.n):
        I.free[i] = 1
        I.Nearest[i] = float('inf')
        I.Pre_distance[i] = -float('inf')
        I.Nearest_proto[i] = 0

    for i in range(P.MaxCluster):
        I.dmaxPrototype[i] = float('inf')
        I.disable[i] = 0

    if P.Init_Aleatoire == 0:
        vector = [float('inf')] * p

        for i in range(P.n):
            for j in range(p):
                if vector[j] > data[i][j]:
                    vector[j] = data[i][j]

        for i in range(P.n):
            dist = P.fdist(vector, data[i], p)
            if dist < d_min:
                d_min = dist
                winner = i

        I.Nearest[winner] = 0
    else:
        winner = random.randint(0, P.n - 1)
        I.Nearest[winner] = 0

    I.Weight[0] = P.n
    I.Nearest_first[0] = 0
    I.Pre_individu[0] = winner
    I.free[winner] = 0
    I.Liste_selectionne[0] = winner
    I.Order_selection[winner] = 0

    for i in range(P.n):
        I.Nearest_proto[i] = 0

    I.C_stable = 0
    I.Ref_distance = -1
    I.Ref_OK = 0
    I.Nb_isole = 0
    I.Nb_bruit = 0
    I.N_instance_Extreme = 10000

    return winner

def init_programme(data, I, P):
    first_instance = 0

    I.Max_distance = 1
    first_instance = InitParametres(data, I, P)
    I.Ref_distance = -1

    return first_instance
def SamplingApproach_PROBA(data, Liste_instance, N_instance, weight, Liste, P):
    I = Internal()
    New_instance = init_programme(data, I, P)

    terminate = 0
    N_instance = 0

    while not terminate:
        N_instance += 1
        InitBoucle(I, N_instance - 1, New_instance)
        New_instance = FindNewInstance_PROBA(data, I, P, N_instance)

        if New_instance != -1:
            ProcessCriteria(N_instance, I, P)
            UpdateAlgorithm(I, N_instance, New_instance)
            if CalculCost(I, P, N_instance) == 1:
                terminate = 1
            else:
                terminate = test_fin(I, P, N_instance)
        else:
            terminate = 1

        if not terminate:
            Update1knnPrototype(data, I, P, N_instance)

    for i in range(N_instance):
        Liste_instance[i] = I.Liste_selectionne[i]
        weight[i] = I.Weight[i]

    if P.Barycentre == 1:
        UpdateWithGravity(data, I, P, N_instance)

    return N_instance


def SamplingApproachP_PROBA(data, n, p, Granularity, prototype, N_instance, Liste_instance, weight, chemin, option):
    MaxCluster = N_instance
    Liste = np.zeros((MaxCluster, p))
    P = InitParamFCNNrule(n)
    InitSingleParamFCNNrule(P)

    P.p = p
    P.n = n
    P.Auto = 1
    P.MaxCluster = MaxCluster
    P.Granularity = Granularity
    P.Barycentre = 0
    P.Init_Aleatoire = option[1]

    P.MaxCluster = MaxCluster

    N_prototype = SamplingApproach_PROBA(data, Liste_instance, N_instance, weight, Liste, P)
    N_prototype = select_instance_with_liste(data, p, Liste_instance, N_prototype, 0, None, prototype)

    if option[2] == 1:
        Output = chemin + 'dmaxPROTRAS.txt' if chemin else 'dmaxPROTRAS.txt'
        EcritFile(Output, 1, P.d_1knn, N_prototype)

        Output = chemin + 'davPROTRAS.txt' if chemin else 'davPROTRAS.txt'
        EcritFile(Output, 1, P.dav_1knn, N_prototype)

        Output = chemin + 'CostPROTRAS.txt' if chemin else 'CostPROTRAS.txt'
        EcritFile(Output, 1, P.Cost_n, N_prototype)


    return N_prototype



def test_SamplingApproachP_PROBA():
    # 创建模拟数据
    data = np.random.rand(100, 10)  # 100个样本，每个样本有10个特征
    n = 10
    p = 5
    Granularity = 3
    prototype = 'random'  # 假设原型选择策略为随机
    N_instance = 20
    Liste_instance = np.random.randint(0, data.shape[0], size=N_instance)  # 随机选择实例索引
    weight = np.random.rand(N_instance)  # 随机分配权重
    chemin = './test_output/'  # 输出文件路径
    option = (1, 0, 1)  # 初始化策略和其他选项

    # 调用 SamplingApproachP_PROBA 函数
    N_prototype = SamplingApproachP_PROBA(data, n, p, Granularity, prototype, N_instance, Liste_instance, weight, chemin, option)
    return N_prototype

if __name__ == "__main__":
    p = test_SamplingApproachP_PROBA()