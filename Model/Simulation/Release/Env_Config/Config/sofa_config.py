from pathlib import Path


class Config:
    def __init__(self):
        self.path = str(Path(__file__).resolve().parents[3])

        # ------------Franka Robot Config------------ #
        self.robot_position = [0.0, 1.45, 0.22]  # sequence:"XYZ"

        self.robot_orientation = [
            0.0,
            0.0,
            90.0,
        ]  # sequence:"XYZ", input degrees, e.g.[0.0, 0.0, 90.0]

        # self.target_positions = [  # franka move positions sequence
        #     [0.0, 1.85, 1.05],
        #     [0.60, 0.95, 1.05],
        # ]

        self.target_positions = [  # franka move positions sequence
            [0.0, 1.85, 0.95],
            [0.58, 1.22, 0.95],
        ]

        self.initial_position = [0.0011, 1.49, 0.90]
        # ------------Sofa Config------------ #
        self.sofa_position = [0.0, 2.14967, 0.06]  # sequence:"XYZ"

        self.sofa_orientation = [
            0.0,
            0.0,
            90.0,
        ]  # sequence:"XYZ", input degrees, e.g.[0.0, 0.0, 90.0]

        self.sofa_scale = [1.1, 1.0, 1.0]  # sequence:"XYZ", e.g.[1.0, 1.0, 1.0]

        self.sofa_prim_path = "/World/Sofa"

        # Washing_Machine_Usd_Path(no need to change)
        self.sofa_usd_path = self.path + "/Assets/Sofa/sofa.usd"

        # ------------Room Config------------ #
        self.room_position = [0.0, 0.0, 0.0]  # sequence:"XYZ"

        self.room_orientation = [
            0.0,
            0.0,
            90.0,
        ]  # sequence:"XYZ", input degrees, e.g.[0.0, 0.0, 90.0]

        self.room_scale = [1.0, 1.0, 1.0]  # sequence:"XYZ", e.g.[1.0, 1.0, 1.0]

        self.room_prim_path = "/World/Room"

        # Room_Usd_Path(no need to change)
        self.room_usd_path = self.path + "/Assets/Scene/sofa_scene/scene.usd"

         # ------------base_layer Config------------ #
        self.base_layer_position = [0.0, 1.32193, 0.0]  # sequence:"XYZ"

        self.base_layer_orientation = [
            0.0,
            0.0,
            90.0,
        ]  # sequence:"XYZ", input degrees, e.g.[0.0, 0.0, 90.0]

        self.base_layer_scale = [0.6, 0.6, 0.8]  # sequence:"XYZ", e.g.[1.0, 1.0, 1.0]

        self.base_layer_prim_path = "/World/Base_Layer"

        # base_layer_Usd_Path(no need to change)
        self.base_layer_usd_path = self.path + "/Assets/Robot_Base/base_layer.usd"

        # ------------basket Config------------ #
        self.basket1_position = [0.47688, 1.21339, 0.14092]  # sequence:"XYZ"
        self.basket2_position = [0.57944, 0.6877, 0.14092]
        self.basket3_position = [-0.50919, 1.221337, 0.14092]
        self.basket4_position = [-0.57944, 0.6877, 0.14092]

        self.basket_orientation = [
            0.0,
            0.0,
            0.0,
        ]  # sequence:"XYZ", input degrees, e.g.[0.0, 0.0, 90.0]

        # self.basket_scale = [0.4, 0.4, 0.4]  # sequence:"XYZ", e.g.[1.0, 1.0, 1.0]
        # self.basket_scale = [0.4, 0.35, 0.4]  ## 四个框子
        self.basket_scale = [0.5, 0.4, 0.4]  ## demo


        self.basket_prim_path = "/World/Basket"

        # basket_Usd_Path(no need to change)
        self.basket_usd_path = self.path + "/Assets/Basket/basket.usd"

        # ------------Point_Cloud Camera Config------------ #
        self.point_cloud_camera_position = [0.0, 2.05, 3.2]

        self.point_cloud_camera_orientation = [0, 90, 90]

        # ------------Recording Camera Config------------ #

        self.recording_camera_position = [2.84108, -0.18312, 2.46482]

        self.recording_camera_orientation = [0.0, 30.0, 150.0]

        # ------------Garment Config------------ #

        # Please make sure the length of (position/orientation/scale) array
        # exactly match the garment num
        self.garment_num = 5

        self.garment_position = [
            [0.0, 1.55, 1.5],
            [0.3, 1.55, 1.3],
            [0.3, 1.55, 2.1],
            [-0.3, 1.55, 1.7],
            [-0.3, 1.55, 1.9],
            [0.0, 1.35, 2.3],
        ]

        self.garment_orientation = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]

        self.garment_scale = [
            [0.0055, 0.0055, 0.0055],
            [0.0055, 0.0055, 0.0055],
            [0.0055, 0.0055, 0.0055],
            [0.0055, 0.0055, 0.0055],
            [0.0055, 0.0055, 0.0055],
            [0.0055, 0.0055, 0.0055],
            [0.0055, 0.0055, 0.0055],
        ]


        # self.garment_num = 10

        # self.garment_position = [
        #     [0.0, 1.55, 1.5],
        #     [0.3, 1.55, 1.3],
        #     [0.3, 1.55, 2.1],
        #     [-0.3, 1.55, 1.7],
        #     [-0.3, 1.55, 1.9],
        #     [0.0, 1.35, 2.3],
        #     [0.0, 1.55, 1.5],
        #     [0.3, 1.55, 1.3],
        #     [0.3, 1.55, 2.1],
        #     [-0.3, 1.55, 1.7],
        #     [-0.3, 1.55, 1.9],
        #     [0.0, 1.35, 2.3],
        # ]

        # self.garment_orientation = [
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        #     [0.0, 0.0, 0.0],
        # ]

        # self.garment_scale = [
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        #     [0.0055, 0.0055, 0.0055],
        # ]

        # 之前使用的衣物资产目录:
        # self.garment_asset_root = "/home/hanwenshuo/code/GraspALL/Reproduction/Assets/Garment"
        self.garment_asset_root = self.path + "/Assets/Garment_New"

        self.clothpath = {
            # Glove
            "cloth0": self.garment_asset_root
            + "/Glove/Glove1.usd",
            "cloth1": self.garment_asset_root
            + "/Glove/Glove2.usd",
            "cloth2": self.garment_asset_root
            + "/Glove/Glove3.usd",
            "cloth3": self.garment_asset_root
            + "/Glove/Glove4.usd",
            "cloth4": self.garment_asset_root
            + "/Glove/Glove5.usd",
            "cloth5": self.garment_asset_root
            + "/Glove/Glove6.usd",
            "cloth6": self.garment_asset_root
            + "/Glove/Glove7.usd",
            "cloth7": self.garment_asset_root
            + "/Glove/Glove8.usd",
            "cloth8": self.garment_asset_root
            + "/Glove/Glove9.usd",
            "cloth9": self.garment_asset_root
            + "/Glove/Glove10.usd",
            "cloth10": self.garment_asset_root
            + "/Glove/Glove11.usd",
            "cloth11": self.garment_asset_root
            + "/Glove/Glove12.usd",
            "cloth12": self.garment_asset_root
            + "/Glove/Glove13.usd",
            "cloth13": self.garment_asset_root
            + "/Glove/Glove14.usd",
            "cloth14": self.garment_asset_root
            + "/Glove/Glove15.usd",
            #
            "cloth15": self.garment_asset_root
            + "/Hat/Hat1.usd",
            "cloth16": self.garment_asset_root
            + "/Hat/Hat2.usd",
            "cloth17": self.garment_asset_root
            + "/Hat/Hat3.usd",
            "cloth18": self.garment_asset_root
            + "/Hat/Hat4.usd",
            "cloth19": self.garment_asset_root
            + "/Hat/Hat5.usd",
            "cloth20": self.garment_asset_root
            + "/Hat/Hat6.usd",
            "cloth21": self.garment_asset_root
            + "/Hat/Hat7.usd",
            "cloth22": self.garment_asset_root
            + "/Hat/Hat8.usd",
            "cloth23": self.garment_asset_root
            + "/Hat/Hat9.usd",
            "cloth24": self.garment_asset_root
            + "/Hat/Hat10.usd",
            "cloth25": self.garment_asset_root
            + "/Hat/Hat11.usd",
            "cloth26": self.garment_asset_root
            + "/Hat/Hat12.usd",
            "cloth27": self.garment_asset_root
            + "/Hat/Hat13.usd",
            "cloth28": self.garment_asset_root
            + "/Hat/Hat14.usd",
            "cloth29": self.garment_asset_root
            + "/Hat/Hat15.usd",
            "cloth30": self.garment_asset_root
            + "/Hat/Hat16.usd",
            "cloth31": self.garment_asset_root
            + "/Hat/Hat17.usd",
            "cloth32": self.garment_asset_root
            + "/Hat/Hat18.usd",
            "cloth33": self.garment_asset_root
            + "/Hat/Hat19.usd",
            "cloth34": self.garment_asset_root
            + "/Hat/Hat20.usd",
            # Scarf
            "cloth35": self.garment_asset_root
            + "/Scarf/Scarf1.usd",
            # Dress-LongShortSleeve
            "cloth36": self.garment_asset_root
            + "/Scarf/Scarf2.usd",
            "cloth37": self.garment_asset_root
            + "/Scarf/Scarf3.usd",
            # Dress-LongTube
            "cloth38": self.garment_asset_root
            + "/Scarf/Scarf4.usd",
            "cloth39": self.garment_asset_root
            + "/Scarf/Scarf5.usd",
            # Dress-ShortGallus
            "cloth40": self.garment_asset_root
            + "/Scarf/Scarf6.usd",
            "cloth41": self.garment_asset_root
            + "/Scarf/Scarf7.usd",
            # one-piece
            "cloth42": self.garment_asset_root
            + "/Scarf/Scarf8.usd",
            "cloth43": self.garment_asset_root
            + "/Scarf/Scarf9.usd",
            "cloth44": self.garment_asset_root
            + "/Scarf/Scarf10.usd",
            # Socks
            "cloth45": self.garment_asset_root
            + "/Socks/Socks1.usd",
            "cloth46": self.garment_asset_root
            + "/Socks/Socks2.usd",
            "cloth47": self.garment_asset_root
            + "/Socks/Socks3.usd",
            # long-skirt
            "cloth48": self.garment_asset_root
            + "/Socks/Socks4.usd",
            "cloth49": self.garment_asset_root
            + "/Socks/Socks5.usd",
            "cloth50": self.garment_asset_root
            + "/Socks/Socks6.usd",
            "cloth51": self.garment_asset_root
            + "/Socks/Socks7.usd",
            "cloth52": self.garment_asset_root
            + "/Socks/Socks8.usd",
            "cloth53": self.garment_asset_root
            + "/Socks/Socks9.usd",
            "cloth54": self.garment_asset_root
            + "/Socks/Socks10.usd",
            "cloth55": self.garment_asset_root
            + "/Socks/Socks11.usd",
            "cloth56": self.garment_asset_root
            + "/Socks/Socks12.usd",
            "cloth57": self.garment_asset_root
            + "/Socks/Socks13.usd",
            "cloth58": self.garment_asset_root
            + "/Socks/Socks14.usd",
            "cloth59": self.garment_asset_root
            + "/Socks/Socks15.usd",
            # Tie
            "cloth60": self.garment_asset_root
            + "/Tie/Tie1.usd",
            "cloth61": self.garment_asset_root
            + "/Tie/Tie2.usd",
            "cloth62": self.garment_asset_root
            + "/Tie/Tie3.usd",
            "cloth63": self.garment_asset_root
            + "/Tie/Tie4.usd",
            "cloth64": self.garment_asset_root
            + "/Tie/Tie5.usd",
            "cloth65": self.garment_asset_root
            + "/Tie/Tie6.usd",
            "cloth66": self.garment_asset_root
            + "/Tie/Tie7.usd",
            "cloth67": self.garment_asset_root
            + "/Tie/Tie8.usd",
            "cloth68": self.garment_asset_root
            + "/Tie/Tie9.usd",
            "cloth69": self.garment_asset_root
            + "/Tie/Tie10.usd",
            # Top
            "cloth70": self.garment_asset_root
            + "/Top/Top1.usd",
            "cloth71": self.garment_asset_root
            + "/Top/Top2.usd",
            "cloth72": self.garment_asset_root
            + "/Top/Top3.usd",
            "cloth73": self.garment_asset_root
            + "/Top/Top4.usd",
            "cloth74": self.garment_asset_root
            + "/Top/Top5.usd",
            "cloth75": self.garment_asset_root
            + "/Top/Top6.usd",
            "cloth76": self.garment_asset_root
            + "/Top/Top7.usd",
            "cloth77": self.garment_asset_root
            + "/Top/Top8.usd",
            "cloth78": self.garment_asset_root
            + "/Top/Top9.usd",
            "cloth79": self.garment_asset_root
            + "/Top/Top10.usd",
            "cloth80": self.garment_asset_root
            + "/Top/Top11.usd",
            "cloth81": self.garment_asset_root
            + "/Top/Top12.usd",
            "cloth82": self.garment_asset_root
            + "/Top/Top13.usd",
            "cloth83": self.garment_asset_root
            + "/Top/Top14.usd",
            "cloth84": self.garment_asset_root
            + "/Top/Top15.usd",
            "cloth85": self.garment_asset_root
            + "/Top/Top16.usd",
            "cloth86": self.garment_asset_root
            + "/Top/Top17.usd",
            "cloth87": self.garment_asset_root
            + "/Top/Top18.usd",
            "cloth88": self.garment_asset_root
            + "/Top/Top19.usd",
            "cloth89": self.garment_asset_root
            + "/Top/Top20.usd",
            # Trousers
            "cloth90": self.garment_asset_root
            + "/Trousers/Trousers1.usd",
            "cloth91": self.garment_asset_root
            + "/Trousers/Trousers2.usd",
            "cloth92": self.garment_asset_root
            + "/Trousers/Trousers3.usd",
            "cloth93": self.garment_asset_root
            + "/Trousers/Trousers4.usd",
            "cloth94": self.garment_asset_root
            + "/Trousers/Trousers5.usd",
            "cloth95": self.garment_asset_root
            + "/Trousers/Trousers6.usd",
            "cloth96": self.garment_asset_root
            + "/Trousers/Trousers7.usd",
            "cloth97": self.garment_asset_root
            + "/Trousers/Trousers8.usd",
            "cloth98": self.garment_asset_root
            + "/Trousers/Trousers9.usd",
            "cloth99": self.garment_asset_root
            + "/Trousers/Trousers10.usd",
            "cloth100": self.garment_asset_root
            + "/Trousers/Trousers11.usd",
            # big clothes
            "cloth101": self.garment_asset_root
            + "/Trousers/Trousers12.usd",
            "cloth102": self.garment_asset_root
            + "/Trousers/Trousers13.usd",
            "cloth103": self.garment_asset_root
            + "/Trousers/Trousers14.usd",
            "cloth104": self.garment_asset_root
            + "/Trousers/Trousers15.usd",
            "cloth105": self.garment_asset_root
            + "/Trousers/Trousers16.usd",
            "cloth106": self.garment_asset_root
            + "/Trousers/Trousers17.usd",
            "cloth107": self.garment_asset_root
            + "/Trousers/Trousers18.usd",
            "cloth108": self.garment_asset_root
            + "/Trousers/Trousers19.usd",
            "cloth109": self.garment_asset_root
            + "/Trousers/Trousers20.usd",
            # Underpants
            "cloth110": self.garment_asset_root
            + "/UnderPants/UnderPants1.usd",
            "cloth111": self.garment_asset_root
            + "/UnderPants/UnderPants2.usd",
            "cloth112": self.garment_asset_root
            + "/UnderPants/UnderPants3.usd",
            "cloth113": self.garment_asset_root
            + "/UnderPants/UnderPants4.usd",
            "cloth114": self.garment_asset_root
            + "/UnderPants/UnderPants5.usd",
            "cloth115": self.garment_asset_root
            + "/UnderPants/UnderPants6.usd",
            "cloth116": self.garment_asset_root
            + "/UnderPants/UnderPants7.usd",
            "cloth117": self.garment_asset_root
            + "/UnderPants/UnderPants8.usd",
            "cloth118": self.garment_asset_root
            + "/UnderPants/UnderPants9.usd",
            "cloth119": self.garment_asset_root
            + "/UnderPants/UnderPants10.usd",
            "cloth120": self.garment_asset_root
            + "/UnderPants/UnderPants11.usd",
            "cloth121": self.garment_asset_root
            + "/UnderPants/UnderPants12.usd",
            "cloth122": self.garment_asset_root
            + "/UnderPants/UnderPants13.usd",
            "cloth123": self.garment_asset_root
            + "/UnderPants/UnderPants14.usd",
            "cloth124": self.garment_asset_root
            + "/UnderPants/UnderPants15.usd",
            "cloth125": self.garment_asset_root
            + "/UnderPants/UnderPants16.usd",
            "cloth126": self.garment_asset_root
            + "/UnderPants/UnderPants17.usd",
            "cloth127": self.garment_asset_root
            + "/UnderPants/UnderPants18.usd",
            "cloth128": self.garment_asset_root
            + "/UnderPants/UnderPants19.usd",
            "cloth129": self.garment_asset_root
            + "/UnderPants/UnderPants20.usd",
        }
        # 之前使用旧目录时，通过 replace 临时切换到 Garment_New；现在直接使用 garment_asset_root。
        # self.clothpath = {
        #     key: value.replace("/Assets/Garment/", "/Assets/Garment_New/")
        #     for key, value in self.clothpath.items()
        # }
